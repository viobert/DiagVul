from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, TextIO

import yaml
from datasets import load_from_disk


from diagvul.annotate.inputs.evidence import numbered_code_text  # noqa: E402
from diagvul.annotate.llm.messages import format_agent_user_content  # noqa: E402
from diagvul.common.env import load_project_env
from diagvul.common.resources import resource_path  # noqa: E402
from diagvul.common.schema import normalize_cwe, normalize_lines  # noqa: E402


PROJECT_ROOT = Path.cwd().resolve()
DEFAULT_CONFIG_PATH = resource_path("configs/annotate/pipeline.yaml")
DEFAULT_PROMPT_FILE = resource_path("prompts/annotate/security_profiler.md")
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "logs" / "data" / "nonvul_security_profiler_prompts.jsonl"
PROMPT_DIR = resource_path("prompts/annotate")
VALID_LABEL_FILTERS = {"all", "vul", "nonvul"}
VALID_SECURITY_PROFILE_SELECTIONS = {"nonvul_high_risk", "nonvul_risk"}
REQUIRED_COLUMNS = {"id", "code", "label"}
SECURITY_PROFILE_REQUIRED_KEYS = {
    "decision",
    "confidence",
    "risk_surface",
    "reason",
}
VALID_SECURITY_PROFILE_DECISIONS = {"non_vul", "vul", "uncertain"}
VALID_SECURITY_PROFILE_CONFIDENCES = {"high", "medium", "low"}
VALID_SECURITY_PROFILE_RISK_SURFACES = {
    "none",
    "memory_bounds",
    "pointer_lifetime",
    "resource_state",
    "injection_path",
    "auth_logic",
    "concurrency",
    "recursion",
    "other",
}
AVAILABLE_PLACEHOLDERS = {
    "code",
    "numbered_code_text",
    "metadata_evidence",
    "diff_evidence",
    "sample_id",
    "source_id",
    "split",
    "project",
    "label",
}
PLACEHOLDER_RE = re.compile(r"\{\{\s*([a-zA-Z0-9_]+)\s*\}\}")
CONDITIONAL_BLOCK_RE = re.compile(
    r"\{\{#\s*([a-zA-Z0-9_]+)\s*\}\}(.*?)\{\{/\s*\1\s*\}\}",
    re.DOTALL,
)


def _json_default(value: Any) -> str:
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )


def _resolve_path(value: str | Path, *, base_dir: Path = PROJECT_ROOT) -> Path:
    raw = str(value)
    expanded = os.path.expandvars(os.path.expanduser(raw))
    if "$" in expanded:
        raise ValueError(f"Unresolved environment variable in path: {raw}")
    path = Path(expanded)
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _resolve_prompt_path(value: str | Path) -> Path:
    raw_path = Path(str(value))
    if raw_path.is_absolute():
        path = raw_path
    elif raw_path.parent == Path("."):
        path = PROMPT_DIR / raw_path
    else:
        path = PROJECT_ROOT / raw_path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path


def _load_prompt(value: str | Path) -> tuple[Path, str]:
    path = _resolve_prompt_path(value)
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Prompt file is empty: {path}")
    return path, text


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a YAML mapping.")
    return raw


def _resolve_dataset_path(config_path: Path, dataset_arg: str | None) -> Path:
    if dataset_arg:
        return _resolve_path(dataset_arg)

    raw = _load_yaml_mapping(config_path)
    dataset = raw.get("dataset")
    if not isinstance(dataset, dict):
        raise ValueError(f"{config_path} must contain a dataset mapping.")
    input_path = str(dataset.get("input_path") or "").strip()
    if not input_path:
        raise ValueError(f"{config_path} must contain a non-empty dataset.input_path.")
    return _resolve_path(input_path)


def _summary_path_for(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.stem}_summary.json")


def _id_key(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        default=_json_default,
    )


def _validate_args(args: argparse.Namespace) -> None:
    if args.label_filter not in VALID_LABEL_FILTERS:
        raise ValueError(f"Unsupported label_filter: {args.label_filter}")
    if args.start < 0:
        raise ValueError(f"start must be >= 0, got {args.start}.")
    if args.limit is not None and args.limit < 1:
        raise ValueError(f"limit must be >= 1 when set, got {args.limit}.")
    if args.progress_every < 1:
        raise ValueError(f"progress_every must be >= 1, got {args.progress_every}.")
    has_profile_results = bool(args.security_profile_results)
    has_profile_selection = bool(args.security_profile_selection)
    if has_profile_results != has_profile_selection:
        raise ValueError(
            "--security-profile-results and --security-profile-selection "
            "must be provided together."
        )
    if has_profile_selection and args.label_filter != "nonvul":
        raise ValueError(
            "Security-profile selection currently requires --label-filter nonvul."
        )


def _validate_dataset_columns(column_names: list[str]) -> None:
    missing = sorted(REQUIRED_COLUMNS - set(column_names))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")


def _label_matches(row: dict[str, Any], label_filter: str) -> bool:
    if label_filter == "all":
        return True
    is_vul = bool(row.get("label"))
    if label_filter == "vul":
        return is_vul
    if label_filter == "nonvul":
        return not is_vul
    raise ValueError(f"Unsupported label_filter: {label_filter}")


def _sample_id(row: dict[str, Any], row_index: int) -> Any:
    value = row.get("id")
    if value is None:
        raise ValueError(f"Dataset row {row_index} has a null id.")
    if isinstance(value, str) and not value.strip():
        raise ValueError(f"Dataset row {row_index} has an empty id.")
    return value


def _load_security_profile_selection(
    path: Path,
    *,
    selection: str,
) -> tuple[set[str], set[str], dict[str, Any]]:
    if selection not in VALID_SECURITY_PROFILE_SELECTIONS:
        raise ValueError(
            f"Unsupported security-profile selection: {selection!r}. "
            f"Available selections: {sorted(VALID_SECURITY_PROFILE_SELECTIONS)}"
        )
    if not path.is_file():
        raise FileNotFoundError(f"Security-profile results not found: {path}")

    all_ids: set[str] = set()
    selected_ids: set[str] = set()
    status_counts: Counter[str] = Counter()
    decision_counts: Counter[str] = Counter()
    confidence_counts: Counter[str] = Counter()
    risk_surface_counts: Counter[str] = Counter()
    selected_model_counts: Counter[str] = Counter()
    selected_confidence_counts: Counter[str] = Counter()
    selected_risk_surface_counts: Counter[str] = Counter()
    sha256 = hashlib.sha256()
    rows = 0

    with path.open("rb") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            sha256.update(raw_line)
            if not raw_line.strip():
                raise ValueError(f"{path}:{line_no} is blank.")
            try:
                row = json.loads(raw_line)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"{path}:{line_no} is not valid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no} must contain a JSON object.")
            if "id" not in row:
                raise ValueError(f"{path}:{line_no} is missing id.")

            sample_id = row["id"]
            sample_key = _id_key(sample_id)
            if sample_key in all_ids:
                raise ValueError(
                    f"{path}:{line_no} contains duplicate id={sample_id!r}."
                )
            all_ids.add(sample_key)

            status = str(row.get("status") or "")
            status_counts[status or "<missing>"] += 1
            if status != "ok":
                raise ValueError(
                    f"{path}:{line_no} has non-ok status={status!r} "
                    f"for id={sample_id!r}."
                )

            parsed = row.get("parsed")
            if not isinstance(parsed, dict):
                raise ValueError(
                    f"{path}:{line_no} parsed must be an object for id={sample_id!r}."
                )
            parsed_keys = set(parsed)
            if parsed_keys != SECURITY_PROFILE_REQUIRED_KEYS:
                raise ValueError(
                    f"{path}:{line_no} parsed keys must be "
                    f"{sorted(SECURITY_PROFILE_REQUIRED_KEYS)}, got "
                    f"{sorted(parsed_keys)} for id={sample_id!r}."
                )

            decision = parsed["decision"]
            confidence = parsed["confidence"]
            risk_surface = parsed["risk_surface"]
            reason = parsed["reason"]
            if decision not in VALID_SECURITY_PROFILE_DECISIONS:
                raise ValueError(
                    f"{path}:{line_no} has invalid decision={decision!r}."
                )
            if confidence not in VALID_SECURITY_PROFILE_CONFIDENCES:
                raise ValueError(
                    f"{path}:{line_no} has invalid confidence={confidence!r}."
                )
            if risk_surface not in VALID_SECURITY_PROFILE_RISK_SURFACES:
                raise ValueError(
                    f"{path}:{line_no} has invalid risk_surface={risk_surface!r}."
                )
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(
                    f"{path}:{line_no} has an empty reason for id={sample_id!r}."
                )

            rows += 1
            decision_counts[decision] += 1
            confidence_counts[confidence] += 1
            risk_surface_counts[risk_surface] += 1
            if selection == "nonvul_high_risk":
                is_selected = (
                    decision == "non_vul"
                    and confidence == "high"
                    and risk_surface != "none"
                )
                rule = {
                    "decision": "non_vul",
                    "confidence": "high",
                    "risk_surface_not": "none",
                }
            elif selection == "nonvul_risk":
                is_selected = decision == "non_vul" and risk_surface != "none"
                rule = {
                    "decision": "non_vul",
                    "risk_surface_not": "none",
                }
            else:
                raise ValueError(f"Unsupported security-profile selection: {selection!r}")
            if is_selected:
                selected_ids.add(sample_key)
                model = str(row.get("model") or "").strip()
                if not model:
                    raise ValueError(
                        f"{path}:{line_no} selected id={sample_id!r} has no model."
                    )
                selected_model_counts[model] += 1
                selected_confidence_counts[confidence] += 1
                selected_risk_surface_counts[risk_surface] += 1

    if rows == 0:
        raise ValueError(f"No security-profile rows loaded from {path}.")
    if not selected_ids:
        raise ValueError(
            f"Security-profile selection {selection!r} selected no rows from {path}."
        )

    summary = {
        "name": selection,
        "security_profile_results": str(path),
        "security_profile_results_sha256": sha256.hexdigest(),
        "profile_rows": rows,
        "selected_profile_rows": len(selected_ids),
        "status_counts": dict(sorted(status_counts.items())),
        "decision_counts": dict(sorted(decision_counts.items())),
        "confidence_counts": dict(sorted(confidence_counts.items())),
        "risk_surface_counts": dict(sorted(risk_surface_counts.items())),
        "selected_model_counts": dict(sorted(selected_model_counts.items())),
        "selected_confidence_counts": dict(sorted(selected_confidence_counts.items())),
        "selected_risk_surface_counts": dict(
            sorted(selected_risk_surface_counts.items())
        ),
        "rule": rule,
    }
    return all_ids, selected_ids, summary


def _metadata_evidence(row: dict[str, Any]) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    cwes = normalize_cwe(row.get("cwe_id"))
    if cwes:
        metadata["dataset_cwe_id"] = cwes
    lines = normalize_lines(row.get("lines"))
    if lines:
        metadata["dataset_labeled_lines"] = lines
    description = str(row.get("description") or "").strip()
    if description:
        metadata["description"] = description
    return metadata


def _prompt_context(
    row: dict[str, Any],
    row_index: int,
    *,
    prompt_keys: set[str],
) -> dict[str, Any]:
    sample_id = _sample_id(row, row_index)
    code = str(row.get("code") or "")
    if not code.strip():
        raise ValueError(f"Empty code for sample id={sample_id!r}.")
    return {
        "numbered_code_text": numbered_code_text(code),
        "metadata_evidence": (
            _metadata_evidence(row) if "metadata_evidence" in prompt_keys else {}
        ),
        "diff_evidence": {"hunks": []} if "diff_evidence" in prompt_keys else {},
        "sample_id": sample_id,
        "source_id": str(row.get("source_id") or ""),
        "split": str(row.get("split") or ""),
        "project": str(row.get("project") or ""),
        "label": bool(row.get("label")),
    }


def _prompt_keys(prompt: str) -> set[str]:
    keys = {match.group(1).strip() for match in PLACEHOLDER_RE.finditer(prompt)}
    keys.update(match.group(1).strip() for match in CONDITIONAL_BLOCK_RE.finditer(prompt))
    return keys


def _validate_prompt_placeholders(prompt_keys: set[str]) -> None:
    unknown = sorted(prompt_keys - AVAILABLE_PLACEHOLDERS)
    if unknown:
        raise ValueError(
            "Prompt uses unsupported placeholder(s): "
            f"{unknown}. Available placeholders: {sorted(AVAILABLE_PLACEHOLDERS)}"
        )


def _build_record(
    *,
    row: dict[str, Any],
    row_index: int,
    role_prompt: str,
    prompt_keys: set[str],
) -> dict[str, Any]:
    context = _prompt_context(row, row_index, prompt_keys=prompt_keys)
    return {
        "id": _sample_id(row, row_index),
        "prompt": format_agent_user_content(
            role="prompt_jsonl",
            role_prompt=role_prompt,
            context=context,
        ),
    }


def export_prompt_jsonl(
    *,
    dataset_path: Path,
    prompt_path: Path,
    role_prompt: str,
    output_path: Path,
    summary_path: Path,
    label_filter: str,
    start: int,
    limit: int | None,
    progress_every: int,
    progress_stream: TextIO | None = None,
    security_profile_results_path: Path | None = None,
    security_profile_selection: str | None = None,
) -> dict[str, Any]:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset path not found: {dataset_path}")
    if output_path == summary_path:
        raise ValueError("output path and summary path must be different.")

    dataset = load_from_disk(str(dataset_path))
    _validate_dataset_columns(list(dataset.column_names))
    if start >= dataset.num_rows:
        raise ValueError(f"start={start} is outside dataset rows={dataset.num_rows}.")
    prompt_keys = _prompt_keys(role_prompt)
    _validate_prompt_placeholders(prompt_keys)

    has_profile_results = security_profile_results_path is not None
    has_profile_selection = security_profile_selection is not None
    if has_profile_results != has_profile_selection:
        raise ValueError(
            "security_profile_results_path and security_profile_selection "
            "must be provided together."
        )
    profile_selected_ids: set[str] | None = None
    profile_summary: dict[str, Any] | None = None
    if security_profile_results_path is not None:
        if label_filter != "nonvul":
            raise ValueError(
                "Security-profile selection currently requires label_filter=nonvul."
            )
        profile_all_ids, profile_selected_ids, profile_summary = (
            _load_security_profile_selection(
                security_profile_results_path,
                selection=str(security_profile_selection),
            )
        )
        expected_profile_ids: set[str] = set()
        for row_index, (sample_id, label) in enumerate(
            zip(dataset["id"], dataset["label"], strict=True)
        ):
            if bool(label):
                continue
            if sample_id is None or (isinstance(sample_id, str) and not sample_id.strip()):
                raise ValueError(f"Dataset row {row_index} has an invalid id.")
            sample_key = _id_key(sample_id)
            if sample_key in expected_profile_ids:
                raise ValueError(
                    f"Dataset contains duplicate non-vul id={sample_id!r}."
                )
            expected_profile_ids.add(sample_key)
        missing_profile_ids = expected_profile_ids - profile_all_ids
        unexpected_profile_ids = profile_all_ids - expected_profile_ids
        if missing_profile_ids or unexpected_profile_ids:
            raise ValueError(
                "Security-profile results do not exactly cover dataset non-vul ids: "
                f"expected={len(expected_profile_ids)}, actual={len(profile_all_ids)}, "
                f"missing={len(missing_profile_ids)}, "
                f"unexpected={len(unexpected_profile_ids)}."
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.parent / f".{output_path.name}.tmp"
    seen_ids: set[str] = set()
    exported = 0
    visited = 0
    first_id: Any | None = None
    last_id: Any | None = None
    selected_source_counts: Counter[str] = Counter()
    started_at = time.time()

    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            for row_index in range(start, dataset.num_rows):
                if limit is not None and exported >= limit:
                    break

                row = dict(dataset[row_index])
                visited += 1
                if not _label_matches(row, label_filter):
                    continue

                sample_id = _sample_id(row, row_index)
                sample_id_key = _id_key(sample_id)
                if (
                    profile_selected_ids is not None
                    and sample_id_key not in profile_selected_ids
                ):
                    continue
                if sample_id_key in seen_ids:
                    raise ValueError(f"Duplicate selected sample id: {sample_id!r}")
                seen_ids.add(sample_id_key)

                record = _build_record(
                    row=row,
                    row_index=row_index,
                    role_prompt=role_prompt,
                    prompt_keys=prompt_keys,
                )
                handle.write(json.dumps(record, ensure_ascii=False, default=_json_default))
                handle.write("\n")

                exported += 1
                first_id = sample_id if first_id is None else first_id
                last_id = sample_id
                source_name = str(row.get("source_id") or "").split("/", 1)[0]
                selected_source_counts[source_name or "<missing>"] += 1
                if progress_stream is not None and exported % progress_every == 0:
                    print(f"exported={exported} last_id={last_id}", file=progress_stream)

        if exported == 0:
            raise ValueError(
                "No rows exported from dataset "
                f"start={start}, limit={limit}, label_filter={label_filter}."
            )
        tmp_path.replace(output_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    elapsed_seconds = round(time.time() - started_at, 3)
    summary = {
        "schema_version": "diagvul.prompt_jsonl_summary.v1",
        "dataset": str(dataset_path),
        "dataset_rows": dataset.num_rows,
        "prompt_file": str(prompt_path),
        "prompt_sha256": hashlib.sha256(prompt_path.read_bytes()).hexdigest(),
        "label_filter": label_filter,
        "start": start,
        "limit": limit,
        "visited_rows": visited,
        "exported_rows": exported,
        "first_id": first_id,
        "last_id": last_id,
        "output": str(output_path),
        "summary": str(summary_path),
        "output_fields": ["id", "prompt"],
        "elapsed_seconds": elapsed_seconds,
    }
    if profile_summary is not None:
        summary["security_profile_selection"] = {
            **profile_summary,
            "selected_source_counts": dict(sorted(selected_source_counts.items())),
        }
    _write_json(summary_path, summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export DiagVul samples as id + rendered prompt JSONL."
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Annotate pipeline config used to resolve the default dataset.",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Input HuggingFace dataset path. Overrides --config dataset.input_path.",
    )
    parser.add_argument(
        "--prompt-file",
        default=str(DEFAULT_PROMPT_FILE),
        help=(
            "Prompt markdown path, or a filename under prompts/annotate/. "
            "Defaults to security_profiler.md."
        ),
    )
    parser.add_argument(
        "--label-filter",
        choices=sorted(VALID_LABEL_FILTERS),
        default="nonvul",
        help="Rows to export by dataset label.",
    )
    parser.add_argument(
        "--security-profile-results",
        default=None,
        help=(
            "Optional first-round security-profile result JSONL. Must be paired "
            "with --security-profile-selection."
        ),
    )
    parser.add_argument(
        "--security-profile-selection",
        choices=sorted(VALID_SECURITY_PROFILE_SELECTIONS),
        default=None,
        help=(
            "Optional strict selection over first-round security-profile results. "
            "nonvul_high_risk keeps decision=non_vul, confidence=high, and "
            "risk_surface!=none. nonvul_risk keeps decision=non_vul and "
            "risk_surface!=none across all confidence levels."
        ),
    )
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help="Output JSONL path. Defaults under logs/data/.",
    )
    parser.add_argument(
        "--summary",
        default=None,
        help="Output summary JSON path. Defaults to <output_stem>_summary.json.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100_000,
        help="Print progress every N exported rows.",
    )
    parser.add_argument(
        "--env-file",
        default=None,
        help="Optional env file. Defaults to env/.env if present.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Disable progress messages.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _validate_args(args)

    load_project_env(Path(args.env_file) if args.env_file else None)
    config_path = _resolve_path(args.config)
    dataset_path = _resolve_dataset_path(config_path, args.dataset)
    prompt_path, role_prompt = _load_prompt(args.prompt_file)
    output_path = _resolve_path(args.output)
    summary_path = _resolve_path(args.summary) if args.summary else _summary_path_for(output_path)
    security_profile_results_path = (
        _resolve_path(args.security_profile_results)
        if args.security_profile_results
        else None
    )
    summary = export_prompt_jsonl(
        dataset_path=dataset_path,
        prompt_path=prompt_path,
        role_prompt=role_prompt,
        output_path=output_path,
        summary_path=summary_path,
        label_filter=args.label_filter,
        start=args.start,
        limit=args.limit,
        progress_every=args.progress_every,
        progress_stream=None if args.quiet else sys.stderr,
        security_profile_results_path=security_profile_results_path,
        security_profile_selection=args.security_profile_selection,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
