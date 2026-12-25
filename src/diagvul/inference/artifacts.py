from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

from .config import canonical_json, sha256_file, sha256_json
from .transport import utc_now


MANIFEST_SCHEMA = "diagvul.gptge-inference-manifest.v1"
SAMPLE_SCHEMA = "diagvul.gptge-inference-sample.v1"


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    payload = json.dumps(
        value,
        ensure_ascii=False,
        indent=2,
        sort_keys=False,
        allow_nan=False,
    ) + "\n"
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _git_output(project_root: Path, *args: str) -> str | None:
    result = subprocess.run(
        ["git", *args],
        cwd=project_root,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def source_provenance(project_root: Path) -> dict[str, Any]:
    diff = subprocess.run(
        ["git", "diff", "--binary", "--no-ext-diff", "--", "src/diagvul/inference", "src/diagvul/resources", "configs/inference"],
        cwd=project_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    ).stdout
    return {
        "git_head": _git_output(project_root, "rev-parse", "HEAD"),
        "git_tree": _git_output(project_root, "rev-parse", "HEAD^{tree}"),
        "tracked_diff_bytes": len(diff),
        "tracked_diff_sha256": hashlib.sha256(diff).hexdigest(),
        "git_status": (_git_output(project_root, "status", "--short", "--", "src/diagvul/inference", "src/diagvul/resources", "configs/inference") or "").splitlines(),
    }


def environment_provenance() -> dict[str, Any]:
    packages: dict[str, str | None] = {}
    for package in ("datasets", "httpx", "openai", "pydantic", "PyYAML", "scikit-learn"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    return {
        "python": sys.version,
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "packages": packages,
    }


def _safe_id(value: Any) -> str:
    result = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))
    return result[:100] or "empty"


class ArtifactStore:
    def __init__(
        self,
        *,
        run_dir: Path,
        run_id: str,
        effective_contract: dict[str, Any],
        selection: dict[str, Any],
        project_root: Path,
        snapshot_paths: Iterable[Path],
    ) -> None:
        self.run_dir = run_dir
        self.run_id = run_id
        self.samples_dir = run_dir / "samples"
        self.events_path = run_dir / "events.jsonl"
        self.manifest_path = run_dir / "manifest.json"
        self.predictions_path = run_dir / "predictions.jsonl"
        self.contract = effective_contract
        self.contract_sha256 = sha256_json(effective_contract)
        self.selection = selection
        self.project_root = project_root
        self.snapshot_paths = list(snapshot_paths)
        self._lock = asyncio.Lock()
        self._manifest: dict[str, Any] | None = None

    def sample_path(self, selection_position: int, sample_id: Any) -> Path:
        return self.samples_dir / f"{selection_position:05d}-{_safe_id(sample_id)}.json"

    def prepare(self) -> dict[str, Any]:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.samples_dir.mkdir(parents=True, exist_ok=True)
        if self.manifest_path.exists():
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if manifest.get("schema_version") != MANIFEST_SCHEMA:
                raise ValueError(f"{self.manifest_path}: unsupported manifest schema")
            if manifest.get("effective_contract_sha256") != self.contract_sha256:
                raise ValueError(
                    f"{self.run_dir}: refusing resume because effective contract changed"
                )
            if manifest.get("selection", {}).get("ordered_ids_sha256") != self.selection.get("ordered_ids_sha256"):
                raise ValueError(f"{self.run_dir}: refusing resume because selection changed")
            interruption_history = manifest.get("interruption_history", [])
            if not isinstance(interruption_history, list):
                raise ValueError(f"{self.manifest_path}: interruption_history must be a list")
            if manifest.get("status") == "incomplete":
                interruption_history.append(
                    {
                        "stopped_at": manifest.get("stopped_at"),
                        "stop_error": manifest.get("stop_error"),
                        "durable_completed_count": manifest.get("durable_completed_count"),
                    }
                )
            manifest["interruption_history"] = interruption_history
            manifest.pop("stopped_at", None)
            manifest.pop("stop_error", None)
            manifest["status"] = "running"
            manifest["resume_count"] = int(manifest.get("resume_count", 0)) + 1
            manifest["last_resumed_at"] = utc_now()
            self._manifest = manifest
        else:
            manifest = {
                "schema_version": MANIFEST_SCHEMA,
                "run_id": self.run_id,
                "status": "running",
                "created_at": utc_now(),
                "resume_count": 0,
                "interruption_history": [],
                "effective_contract_sha256": self.contract_sha256,
                "selection": self.selection,
                "source_provenance": source_provenance(self.project_root),
                "environment": environment_provenance(),
                "artifacts": {
                    "effective_contract": "effective_contract.json",
                    "events": "events.jsonl",
                    "samples": "samples/",
                    "predictions": "predictions.jsonl",
                },
            }
            self._manifest = manifest
            _atomic_json(self.run_dir / "effective_contract.json", self.contract)
            self._snapshot_contract_files()
        _atomic_json(self.manifest_path, self._manifest)
        return self._manifest

    def _snapshot_contract_files(self) -> None:
        snapshot_root = self.run_dir / "contract_snapshot"
        manifest: list[dict[str, Any]] = []
        for source in sorted(set(path.resolve() for path in self.snapshot_paths)):
            if not source.is_file():
                raise FileNotFoundError(source)
            package_root = Path(__file__).resolve().parents[1]
            if source.is_relative_to(package_root):
                relative = Path("package/diagvul") / source.relative_to(package_root)
            elif source.is_relative_to(self.project_root):
                relative = Path("workspace") / source.relative_to(self.project_root)
            else:
                # Explicit external configuration is copied by content identity,
                # without disclosing the source machine's directory structure.
                relative = Path("external") / sha256_file(source) / source.name
            destination = snapshot_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            manifest.append(
                {
                    "path": relative.as_posix(),
                    "sha256": sha256_file(source),
                    "size_bytes": source.stat().st_size,
                }
            )
        _atomic_json(
            snapshot_root / "manifest.json",
            {
                "files": manifest,
                "files_sha256": sha256_json(manifest),
            },
        )

    def completed_positions(self) -> set[int]:
        completed: set[int] = set()
        for path in self.samples_dir.glob("*.json"):
            try:
                sample = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"{path}: unreadable sample artifact") from exc
            if sample.get("effective_contract_sha256") != self.contract_sha256:
                raise ValueError(f"{path}: sample contract does not match run")
            if sample.get("status") in {"ok", "invalid_prediction"}:
                position = sample.get("selection_position")
                if isinstance(position, bool) or not isinstance(position, int):
                    raise ValueError(f"{path}: invalid selection_position")
                completed.add(position)
        return completed

    def previous_sample(self, selection_position: int, sample_id: Any) -> dict[str, Any] | None:
        path = self.sample_path(selection_position, sample_id)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def response_id_registry(self) -> dict[str, str]:
        registry: dict[str, str] = {}
        for path in self.samples_dir.glob("*.json"):
            sample = json.loads(path.read_text(encoding="utf-8"))
            protocol_attempts = sample.get("protocol_attempts", [])
            if not isinstance(protocol_attempts, list):
                raise ValueError(f"{path}: protocol_attempts must be a list")
            for attempt in protocol_attempts:
                if not isinstance(attempt, dict):
                    raise ValueError(f"{path}: protocol attempt must be an object")
                response = attempt.get("response")
                request_id = attempt.get("request_id")
                response_id = response.get("id") if isinstance(response, dict) else None
                if response_id is None:
                    continue
                if not isinstance(response_id, str) or not response_id:
                    raise ValueError(f"{path}: response id must be a non-empty string")
                if not isinstance(request_id, str) or not request_id:
                    raise ValueError(f"{path}: request id must be a non-empty string")
                previous = registry.get(response_id)
                if previous is not None and previous != request_id:
                    raise ValueError(
                        f"{path}: response id {response_id!r} is shared by "
                        f"requests {previous!r} and {request_id!r}"
                    )
                registry[response_id] = request_id
        return registry

    async def write_sample(self, sample: dict[str, Any]) -> None:
        async with self._lock:
            path = self.sample_path(sample["selection_position"], sample["id"])
            _atomic_json(path, sample)
            with self.events_path.open("a", encoding="utf-8") as handle:
                event = {
                    "at": utc_now(),
                    "event": "sample_persisted",
                    "selection_position": sample["selection_position"],
                    "dataset_index": sample["dataset_index"],
                    "id": sample["id"],
                    "status": sample["status"],
                    "sample_path": path.relative_to(self.run_dir).as_posix(),
                    "sample_sha256": sha256_file(path),
                }
                handle.write(canonical_json(event) + "\n")
                handle.flush()
                os.fsync(handle.fileno())

    def finalize_predictions(self, expected_count: int) -> list[dict[str, Any]]:
        samples: list[dict[str, Any]] = []
        for path in self.samples_dir.glob("*.json"):
            sample = json.loads(path.read_text(encoding="utf-8"))
            if sample.get("status") in {"ok", "invalid_prediction"}:
                samples.append(sample)
        samples.sort(key=lambda row: row["selection_position"])
        positions = [row["selection_position"] for row in samples]
        if positions != list(range(expected_count)):
            missing = sorted(set(range(expected_count)) - set(positions))
            raise RuntimeError(
                f"cannot finalize: complete={len(samples)}/{expected_count}, missing={missing[:20]}"
            )
        temporary = self.predictions_path.with_name(f".{self.predictions_path.name}.{os.getpid()}.tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            for sample in samples:
                prediction = sample["prediction_record"]
                handle.write(canonical_json(prediction) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self.predictions_path)
        return samples

    def update_manifest(self, **updates: Any) -> None:
        if self._manifest is None:
            raise RuntimeError("artifact store was not prepared")
        self._manifest.update(updates)
        _atomic_json(self.manifest_path, self._manifest)


__all__ = ["ArtifactStore", "MANIFEST_SCHEMA", "SAMPLE_SCHEMA"]
