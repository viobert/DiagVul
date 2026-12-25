from __future__ import annotations

from pathlib import Path
from typing import Any

from datasets import Dataset, Features, List, Value, load_from_disk

from diagvul.annotate.repair.registry import (
    PRIMARY,
    issue_ids,
    mapped_primary_localization,
    variant_code,
    variant_id,
)
from diagvul.annotate.runs.artifact_io import write_jsonl
from diagvul.annotate.schema import (
    CweIssueAssignment,
    RepairIssueReport,
    SecurityVerifierDecision,
)
from diagvul.common.io import write_summary


ANNOTATED_DATASET_EXPORT_POLICIES = {
    "accepted-only",
    "accepted-and-review",
    "all-status",
}

DATASET_BASE_COLUMNS = (
    "id",
    "source_id",
    "split",
    "project",
    "code",
    "fixed_code",
    "label",
)

INFO_VUL_KEYS = {
    "issue_id",
    "primary_lines",
    "supporting_lines",
    "cwe_id",
    "cwe_evidence_summary",
    "cwe_rejected_alternatives",
    "line_localization",
    "reason_summary",
    "fix_reason_summary",
    "keywords",
}

INFO_NONVUL_KEYS = {
    "operation_lines",
    "protection_lines",
    "risk_surface",
    "danger_point",
    "safety_basis",
    "reason_summary",
}

LINE_ROLE_KEYS = {"line", "role", "reason"}
CWE_ALTERNATIVE_KEYS = {"cwe_id", "reason"}

REQUIRED_INPUT_COLUMNS = {
    "id",
    "source_id",
    "split",
    "project",
    "cwe_id",
    "code",
    "fixed_code",
    "lines",
    "description",
    "label",
}


def _structured_response(run: dict[str, Any]) -> dict[str, Any]:
    response = run.get("structured_response") or {}
    return response if isinstance(response, dict) else {}


def build_sample_result_jsonl_record(
    *,
    state: dict[str, Any],
    agent_runs: list[dict[str, Any]],
    observability_runs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    observed = observability_runs if observability_runs is not None else agent_runs
    substage_metrics = [
        {"agent": str(run.get("agent_role") or ""), **metric}
        for run in observed
        for metric in (run.get("substage_metrics") or [])
        if isinstance(metric, dict)
    ]
    result = {
        "id": state["sample_id"],
        "execution": state["execution"],
        "decision": state.get("decision"),
        "stop_node": state.get("stop_node"),
        "workflow": [
            {
                "step": index,
                "agent": str(run.get("agent_role") or ""),
                "token_usage": run.get("token_usage"),
                "output": _structured_response(run),
            }
            for index, run in enumerate(agent_runs, start=1)
        ],
        "node_metrics": [
            {
                "step": index,
                "agent": str(run.get("agent_role") or ""),
                "status": str(run.get("status") or "ok"),
                "model": str(run.get("model") or ""),
                "duration_ms": run.get("duration_ms"),
                "token_usage": run.get("token_usage"),
                "transport_metrics": run.get("transport_metrics"),
            }
            for index, run in enumerate(observed, start=1)
        ],
        "substage_metrics": substage_metrics,
    }
    if state.get("input_validation"):
        result["input_validation"] = dict(state["input_validation"])
    return result


def build_failed_sample_result_jsonl_record(
    *,
    sample: dict[str, Any],
    error: dict[str, Any],
    observability_runs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    observed = observability_runs or []
    return {
        "id": sample.get("id"),
        "execution": "error",
        "decision": None,
        "stop_node": str(error.get("stop_node") or "workflow"),
        "error": dict(error),
        "workflow": [],
        "node_metrics": [
            {
                "step": index,
                "agent": str(run.get("agent_role") or ""),
                "status": str(run.get("status") or "error"),
                "model": str(run.get("model") or ""),
                "duration_ms": run.get("duration_ms"),
                "token_usage": run.get("token_usage"),
                "transport_metrics": run.get("transport_metrics"),
            }
            for index, run in enumerate(observed, start=1)
        ],
        "substage_metrics": [
            {"agent": str(run.get("agent_role") or ""), **metric}
            for run in observed
            for metric in (run.get("substage_metrics") or [])
            if isinstance(metric, dict)
        ],
    }


def _latest_response(agent_runs: list[dict[str, Any]], role: str) -> dict[str, Any]:
    for run in reversed(agent_runs):
        if run.get("agent_role") == role:
            return _structured_response(run)
    return {}


def _line_localization_export(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, dict):
        return []
    return [
        {
            "line": int(item["line"]),
            "role": str(item.get("role") or ""),
            "reason": str(item.get("reason") or ""),
        }
        for item in value.get("line_roles") or []
        if isinstance(item, dict) and isinstance(item.get("line"), int)
    ]


def build_vulnerability_info(
    *, state: dict[str, Any], agent_runs: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    registry = state.get("repair_state") or {}
    final_summary = registry.get("final_summary") or {}
    summary_by_id = {
        str(item.get("issue_id")): item
        for item in final_summary.get("issues") or []
        if isinstance(item, dict) and item.get("issue_id")
    }
    if not summary_by_id:
        return []
    cwe_response = _latest_response(agent_runs, "cwe_candidate_validator")
    cwe_by_id = {
        str(item.get("issue_id")): item
        for item in cwe_response.get("issue_cwes") or []
        if isinstance(item, dict) and item.get("issue_id")
    }
    issues: list[dict[str, Any]] = []
    for issue_id in issue_ids(registry, kind=PRIMARY):
        summary = summary_by_id.get(issue_id)
        if not isinstance(summary, dict):
            continue
        report = RepairIssueReport.model_validate(summary)
        raw_assignment = cwe_by_id.get(issue_id)
        cwe_assignment = (
            CweIssueAssignment.model_validate(raw_assignment)
            if isinstance(raw_assignment, dict)
            else None
        )
        cwe = cwe_assignment.cwe_id if cwe_assignment else ""
        rejected_alternatives = (
            [item.model_dump() for item in cwe_assignment.rejected_alternatives]
            if cwe_assignment
            else []
        )
        issues.append(
            {
                "issue_id": issue_id,
                "primary_lines": list(report.primary_lines),
                "supporting_lines": list(report.supporting_lines),
                "cwe_id": [cwe] if cwe else [],
                "cwe_evidence_summary": (
                    cwe_assignment.evidence_summary if cwe_assignment else ""
                ),
                "cwe_rejected_alternatives": rejected_alternatives,
                "line_localization": _line_localization_export(
                    mapped_primary_localization(registry, issue_id)
                ),
                "reason_summary": report.reason_summary,
                "fix_reason_summary": report.fix_reason_summary,
                "keywords": list(report.keywords),
            }
        )
    return issues


def build_nonvulnerability_info(
    *, state: dict[str, Any], agent_runs: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    if not (
        state.get("execution") == "completed"
        and state.get("decision") == "accepted"
    ):
        return []
    response_payload = _latest_response(agent_runs, "security_verifier")
    if not response_payload:
        raise ValueError("Accepted non-vul sample has no security_verifier result.")
    response = SecurityVerifierDecision.model_validate(response_payload)
    if response.decision != "non_vul" or response.quality not in {"high", "medium"}:
        raise ValueError(
            "Accepted non-vul sample requires security_verifier decision=non_vul "
            "and quality in {high, medium}."
        )
    return [
        {
            "operation_lines": list(response.focus_lines),
            "protection_lines": list(response.safety_lines),
            "risk_surface": response.risk_surface,
            "danger_point": response.danger_point,
            "safety_basis": response.safety_basis,
            "reason_summary": response.final_reason,
        }
    ]


def _validate_required_input(record: dict[str, Any]) -> None:
    missing = [key for key in REQUIRED_INPUT_COLUMNS if key not in record]
    if missing:
        raise ValueError(
            "Cannot export annotated dataset record with missing columns: "
            f"{missing}"
        )


def _base_dataset_record(sample: dict[str, Any]) -> dict[str, Any]:
    _validate_required_input(sample)
    return {
        "id": sample["id"],
        "source_id": sample["source_id"],
        "split": sample["split"],
        "project": sample["project"],
        "code": sample["code"],
        "fixed_code": "",
        "label": sample["label"],
    }


def build_annotated_dataset_record(
    *,
    sample: dict[str, Any],
    state: dict[str, Any],
    agent_runs: list[dict[str, Any]],
) -> dict[str, Any]:
    record = _base_dataset_record(sample)
    registry = state.get("repair_state") or {}
    annotation_id = variant_id(registry, "annotation")
    fixed_id = variant_id(registry, "all_fixed")
    if annotation_id:
        record["code"] = variant_code(registry, annotation_id)
    route = str(state.get("route") or "")
    accepted_vulnerability = (
        state.get("execution") == "completed"
        and state.get("decision") == "accepted"
        and route == "vul_annotation"
    )
    if accepted_vulnerability and not fixed_id:
        raise ValueError("Accepted vulnerability sample has no all_fixed code variant.")
    if accepted_vulnerability and fixed_id:
        record["fixed_code"] = variant_code(registry, fixed_id)
    record["info_vul"] = []
    record["info_nonvul"] = []
    if state.get("agent_errors") or state.get("errors"):
        return record

    if route == "vul_annotation":
        record["info_vul"] = build_vulnerability_info(
            state=state,
            agent_runs=agent_runs,
        )
        if accepted_vulnerability and not record["info_vul"]:
            raise ValueError("Accepted vulnerability sample has no vulnerability info.")
    elif route == "nonvul_assessment":
        record["info_nonvul"] = build_nonvulnerability_info(
            state=state,
            agent_runs=agent_runs,
        )
        if (
            state.get("execution") == "completed"
            and state.get("decision") == "accepted"
            and not record["info_nonvul"]
        ):
            raise ValueError("Accepted non-vulnerability sample has no security info.")
    else:
        raise ValueError(f"Unsupported annotation route for export: {route or 'missing'}.")
    return record


def build_failed_annotated_dataset_record(
    *,
    sample: dict[str, Any],
    error: dict[str, Any],
) -> dict[str, Any]:
    record = _base_dataset_record(sample)
    record["info_vul"] = []
    record["info_nonvul"] = []
    return record


def write_sample_result_jsonl(*, path: Path, records: list[dict[str, Any]]) -> None:
    write_jsonl(path, records)


def write_dataset_record_jsonl(*, path: Path, records: list[dict[str, Any]]) -> None:
    write_jsonl(path, [normalize_annotated_dataset_record(record) for record in records])


def _require_exact_keys(value: dict[str, Any], expected: set[str], *, label: str) -> None:
    actual = set(value)
    if actual != expected:
        raise ValueError(
            f"{label} fields mismatch: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}."
        )


def _validate_line_list(value: Any, *, label: str) -> None:
    if not isinstance(value, list) or any(not isinstance(line, int) for line in value):
        raise ValueError(f"{label} must be a list of integers.")


def _validate_vulnerability_info(items: list[Any]) -> None:
    for index, item in enumerate(items):
        label = f"info_vul[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{label} must be an object.")
        _require_exact_keys(item, INFO_VUL_KEYS, label=label)
        _validate_line_list(item["primary_lines"], label=f"{label}.primary_lines")
        _validate_line_list(
            item["supporting_lines"], label=f"{label}.supporting_lines"
        )
        if not isinstance(item["cwe_id"], list) or any(
            not isinstance(cwe_id, str) for cwe_id in item["cwe_id"]
        ):
            raise ValueError(f"{label}.cwe_id must be a list of strings.")
        text_fields = {
            "issue_id",
            "cwe_evidence_summary",
            "reason_summary",
            "fix_reason_summary",
        }
        if any(not isinstance(item[field], str) for field in text_fields):
            raise ValueError(f"{label} text fields must all be strings.")
        keywords = item["keywords"]
        if not isinstance(keywords, list) or any(
            not isinstance(keyword, str) for keyword in keywords
        ):
            raise ValueError(f"{label}.keywords must be a list of strings.")
        alternatives = item["cwe_rejected_alternatives"]
        if not isinstance(alternatives, list):
            raise ValueError(f"{label}.cwe_rejected_alternatives must be a list.")
        for alternative_index, alternative in enumerate(alternatives):
            alternative_label = (
                f"{label}.cwe_rejected_alternatives[{alternative_index}]"
            )
            if not isinstance(alternative, dict):
                raise ValueError(f"{alternative_label} must be an object.")
            _require_exact_keys(
                alternative,
                CWE_ALTERNATIVE_KEYS,
                label=alternative_label,
            )
            if any(
                not isinstance(alternative[field], str)
                for field in CWE_ALTERNATIVE_KEYS
            ):
                raise ValueError(f"{alternative_label} fields must be strings.")
        roles = item["line_localization"]
        if not isinstance(roles, list):
            raise ValueError(f"{label}.line_localization must be a list.")
        for role_index, role in enumerate(roles):
            role_label = f"{label}.line_localization[{role_index}]"
            if not isinstance(role, dict):
                raise ValueError(f"{role_label} must be an object.")
            _require_exact_keys(role, LINE_ROLE_KEYS, label=role_label)
            if (
                not isinstance(role["line"], int)
                or not isinstance(role["role"], str)
                or not isinstance(role["reason"], str)
            ):
                raise ValueError(f"{role_label} has invalid field types.")


def _validate_accepted_vulnerability_info(items: list[dict[str, Any]]) -> None:
    for index, item in enumerate(items):
        label = f"info_vul[{index}]"
        required_text = {
            "issue_id",
            "cwe_evidence_summary",
            "reason_summary",
            "fix_reason_summary",
        }
        if any(not item[field].strip() for field in required_text):
            raise ValueError(f"{label} has an empty required text field.")
        if not item["primary_lines"] or not item["cwe_id"]:
            raise ValueError(f"{label} requires primary_lines and cwe_id.")
        roles = item["line_localization"]
        if not roles or not any(role["role"] == "root_cause" for role in roles):
            raise ValueError(f"{label} requires root-cause line localization.")
        keywords = item["keywords"]
        if not 3 <= len(keywords) <= 6:
            raise ValueError(f"{label}.keywords must contain 3 to 6 items.")
        if any(
            not keyword.strip() or keyword != keyword.strip()
            for keyword in keywords
        ):
            raise ValueError(f"{label}.keywords contains an invalid item.")
        normalized_keywords = [keyword.casefold() for keyword in keywords]
        if len(normalized_keywords) != len(set(normalized_keywords)):
            raise ValueError(f"{label}.keywords cannot contain duplicates.")
        if any(
            not alternative["cwe_id"].strip()
            or not alternative["reason"].strip()
            for alternative in item["cwe_rejected_alternatives"]
        ):
            raise ValueError(f"{label} has an incomplete rejected CWE alternative.")


def _validate_nonvulnerability_info(items: list[Any]) -> None:
    for index, item in enumerate(items):
        label = f"info_nonvul[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{label} must be an object.")
        _require_exact_keys(item, INFO_NONVUL_KEYS, label=label)
        _validate_line_list(item["operation_lines"], label=f"{label}.operation_lines")
        _validate_line_list(
            item["protection_lines"], label=f"{label}.protection_lines"
        )
        text_fields = INFO_NONVUL_KEYS - {"operation_lines", "protection_lines"}
        if any(not isinstance(item[field], str) for field in text_fields):
            raise ValueError(f"{label} text fields must all be strings.")


def _validate_accepted_nonvulnerability_info(
    items: list[dict[str, Any]],
) -> None:
    for index, item in enumerate(items):
        label = f"info_nonvul[{index}]"
        if not item["operation_lines"] or not item["protection_lines"]:
            raise ValueError(
                f"{label} requires operation_lines and protection_lines."
            )
        text_fields = INFO_NONVUL_KEYS - {"operation_lines", "protection_lines"}
        if any(not item[field].strip() for field in text_fields):
            raise ValueError(f"{label} has an empty required text field.")


def normalize_annotated_dataset_record(record: dict[str, Any]) -> dict[str, Any]:
    """Normalize a current-schema internal record without source metadata."""

    missing = [key for key in DATASET_BASE_COLUMNS if key not in record]
    if missing:
        raise ValueError(f"Annotation dataset record is missing columns: {missing}")
    if "issues" in record:
        raise ValueError(
            "Legacy issues schema is not supported; rerun annotation with the "
            "current info_vul/info_nonvul schema."
        )
    legacy_execution_fields = sorted(
        key for key in record if key.startswith("annotate_")
    )
    if legacy_execution_fields:
        raise ValueError(
            "Legacy execution fields are not supported in dataset records: "
            f"{legacy_execution_fields}."
        )
    info_vul = record.get("info_vul")
    info_nonvul = record.get("info_nonvul")
    if not isinstance(info_vul, list) or not isinstance(info_nonvul, list):
        raise ValueError("info_vul and info_nonvul must both be lists.")
    _validate_vulnerability_info(info_vul)
    _validate_nonvulnerability_info(info_nonvul)

    normalized = {key: record[key] for key in DATASET_BASE_COLUMNS}
    normalized["info_vul"] = info_vul
    normalized["info_nonvul"] = info_nonvul
    return normalized


def prepare_annotated_dataset_export_records(
    records: list[dict[str, Any]],
    *,
    policy: str,
    result_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Pair data with run results and prepare the selected public schema."""

    if policy not in ANNOTATED_DATASET_EXPORT_POLICIES:
        raise ValueError(f"Unsupported annotated dataset export policy: {policy!r}.")
    prepared: list[dict[str, Any]] = []
    if len(records) != len(result_records):
        raise ValueError("Dataset records and result records must have equal length.")
    for source, result in zip(records, result_records, strict=True):
        record = normalize_annotated_dataset_record(source)
        if str(record["id"]) != str(result.get("id")):
            raise ValueError("Dataset record/result id mismatch during export.")
        execution = str(result.get("execution") or "")
        decision = str(result.get("decision") or "")
        accepted = execution == "completed" and decision == "accepted"
        if not accepted and str(record["fixed_code"]).strip():
            raise ValueError("Only accepted vulnerability records may have fixed_code.")
        if accepted and bool(record["label"]):
            if not str(record["fixed_code"]).strip() or not record["info_vul"]:
                raise ValueError(
                    "Accepted vulnerability record requires fixed_code and info_vul."
                )
            _validate_accepted_vulnerability_info(record["info_vul"])
            if record["info_nonvul"]:
                raise ValueError(
                    "Accepted vulnerability record must have empty info_nonvul."
                )
        if accepted and not bool(record["label"]):
            if record["info_vul"] or not record["info_nonvul"]:
                raise ValueError(
                    "Accepted non-vulnerability record requires only info_nonvul."
                )
            _validate_accepted_nonvulnerability_info(record["info_nonvul"])
        if policy == "accepted-only" and not (
            execution == "completed" and decision == "accepted"
        ):
            raise ValueError(
                "accepted-only export received a non-accepted record: "
                f"id={record['id']!r}, execution={execution!r}, decision={decision!r}."
            )
        exported = {key: record[key] for key in DATASET_BASE_COLUMNS}
        exported["info_vul"] = record["info_vul"]
        exported["info_nonvul"] = record["info_nonvul"]
        if policy != "accepted-only":
            exported["annotation_status"] = (
                decision if execution == "completed" else "error"
            )
        prepared.append(exported)
    return prepared


def filter_annotated_dataset_records(
    records: list[dict[str, Any]],
    *,
    policy: str,
    result_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if policy not in ANNOTATED_DATASET_EXPORT_POLICIES:
        raise ValueError(
            "Unsupported annotated dataset export policy: "
            f"{policy!r}. Expected one of {sorted(ANNOTATED_DATASET_EXPORT_POLICIES)}."
        )
    if len(records) != len(result_records):
        raise ValueError("Dataset records and result records must have equal length.")
    if policy == "all-status":
        for record, result in zip(records, result_records, strict=True):
            if str(record.get("id")) != str(result.get("id")):
                raise ValueError("Dataset record/result id mismatch during filtering.")
        return list(records), list(result_records)

    filtered: list[dict[str, Any]] = []
    filtered_results: list[dict[str, Any]] = []
    for record, result in zip(records, result_records, strict=True):
        if str(record.get("id")) != str(result.get("id")):
            raise ValueError("Dataset record/result id mismatch during filtering.")
        execution = str(result.get("execution") or "")
        decision = str(result.get("decision") or "")
        if execution != "completed":
            continue
        if decision == "accepted":
            filtered.append(record)
            filtered_results.append(result)
        elif policy == "accepted-and-review" and decision == "review":
            filtered.append(record)
            filtered_results.append(result)
    return filtered, filtered_results


def info_vul_feature() -> List:
    return List(
        {
            "issue_id": Value("string"),
            "primary_lines": List(Value("int32")),
            "supporting_lines": List(Value("int32")),
            "cwe_id": List(Value("string")),
            "cwe_evidence_summary": Value("string"),
            "cwe_rejected_alternatives": List(
                {
                    "cwe_id": Value("string"),
                    "reason": Value("string"),
                }
            ),
            "line_localization": List(
                {
                    "line": Value("int32"),
                    "role": Value("string"),
                    "reason": Value("string"),
                }
            ),
            "reason_summary": Value("string"),
            "fix_reason_summary": Value("string"),
            "keywords": List(Value("string")),
        }
    )


def info_nonvul_feature() -> List:
    return List(
        {
            "operation_lines": List(Value("int32")),
            "protection_lines": List(Value("int32")),
            "risk_surface": Value("string"),
            "danger_point": Value("string"),
            "safety_basis": Value("string"),
            "reason_summary": Value("string"),
        }
    )


def write_annotated_dataset(
    *,
    output_path: Path,
    records: list[dict[str, Any]],
    summary_path: Path | None = None,
) -> dict[str, Any]:
    if not records:
        raise ValueError("Cannot write annotated dataset with no records.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        import shutil

        shutil.rmtree(output_path)
    base_records = [
        {
            key: value
            for key, value in record.items()
            if key not in {"info_vul", "info_nonvul"}
        }
        for record in records
    ]
    inferred = Dataset.from_list(base_records)
    feature_values = dict(inferred.features)
    feature_values["info_vul"] = info_vul_feature()
    feature_values["info_nonvul"] = info_nonvul_feature()
    dataset = Dataset.from_list(records, features=Features(feature_values))
    dataset.save_to_disk(str(output_path))
    reloaded = load_from_disk(str(output_path))
    if reloaded.num_rows != len(records):
        raise ValueError(
            "Annotated dataset round-trip row count mismatch: "
            f"expected={len(records)}, actual={reloaded.num_rows}."
        )
    if reloaded.features.get("info_vul") != info_vul_feature():
        raise ValueError("Annotated dataset round-trip changed the info_vul feature.")
    if reloaded.features.get("info_nonvul") != info_nonvul_feature():
        raise ValueError("Annotated dataset round-trip changed the info_nonvul feature.")
    default_summary_path = output_path.parent / f"{output_path.name}_summary.json"
    summary = write_summary(reloaded, summary_path or default_summary_path)
    summary["output"] = str(output_path)
    return summary
