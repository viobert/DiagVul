from __future__ import annotations

import operator
import re
from typing import Annotated, Any, Literal, NotRequired, TypedDict

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agent.config import (
    CWE_RETRIEVAL_VALIDATOR_MAX_REJECTED_ALTERNATIVES,
)


Confidence = Literal["high", "medium", "low"]
LineNumber = Annotated[int, Field(ge=1)]
SecurityRiskSurface = Literal[
    "none",
    "memory_bounds",
    "pointer_lifetime",
    "resource_state",
    "injection_path",
    "auth_logic",
    "concurrency",
    "recursion",
    "other",
]


class EvidenceLine(BaseModel):
    model_config = ConfigDict(extra="forbid")

    line: LineNumber | None = None
    reason: str


class CodeEvidenceLine(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    line: LineNumber
    reason: str

    @field_validator("reason")
    @classmethod
    def _reason_is_present(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("evidence line reason must not be empty.")
        return value


class IssueLine(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    line: LineNumber
    role: Literal["root_cause", "sink", "context"]
    reason: str

    @field_validator("reason")
    @classmethod
    def _reason_is_present(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("line role reason must not be empty.")
        return value


class LocalizedIssue(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    issue_id: str
    summary: str
    line_roles: list[IssueLine]
    repair_goal: str

    @model_validator(mode="after")
    def _line_roles_include_actionable_line(self) -> "LocalizedIssue":
        if not self.issue_id.strip():
            raise ValueError("issue_id is required for a localized issue.")
        if self.issue_id != self.issue_id.strip():
            raise ValueError("issue_id must be preserved without surrounding whitespace.")
        if not self.summary.strip():
            raise ValueError("summary is required for a localized issue.")
        if not self.repair_goal.strip():
            raise ValueError("repair_goal is required for a localized issue.")
        if not self.line_roles:
            raise ValueError("line_roles is required for a localized issue.")
        if not any(item.role == "root_cause" for item in self.line_roles):
            raise ValueError(
                "line_roles must include at least one root_cause line."
            )
        lines = [item.line for item in self.line_roles]
        if len(lines) != len(set(lines)):
            raise ValueError("line_roles cannot repeat a code line.")
        return self


class RepairIssueReport(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    issue_id: str
    primary_lines: list[LineNumber]
    supporting_lines: list[LineNumber]
    reason_summary: str
    fix_reason_summary: str
    keywords: list[str]

    @field_validator("keywords")
    @classmethod
    def _keywords_are_lexical_terms(cls, value: list[str]) -> list[str]:
        if not 3 <= len(value) <= 6:
            raise ValueError("keywords must contain 3 to 6 items.")
        if any(not item.strip() or item != item.strip() for item in value):
            raise ValueError("keywords must be non-empty and have no surrounding whitespace.")
        normalized = [item.casefold() for item in value]
        if len(normalized) != len(set(normalized)):
            raise ValueError("keywords cannot contain duplicates.")
        if any(re.search(r"\bCWE-\d+\b", item, re.IGNORECASE) for item in value):
            raise ValueError("keywords must not contain CWE ids.")
        return value

    @model_validator(mode="after")
    def _report_fields_required(self) -> "RepairIssueReport":
        if not self.issue_id.strip():
            raise ValueError("issue_id is required for a final issue summary.")
        if not self.primary_lines:
            raise ValueError("primary_lines is required for a final issue summary.")
        if len(self.primary_lines) != len(set(self.primary_lines)):
            raise ValueError("primary_lines cannot contain duplicates.")
        if len(self.supporting_lines) != len(set(self.supporting_lines)):
            raise ValueError("supporting_lines cannot contain duplicates.")
        overlap = sorted(set(self.primary_lines).intersection(self.supporting_lines))
        if overlap:
            raise ValueError(
                "primary_lines and supporting_lines must be disjoint: "
                f"{overlap}."
            )
        if not self.reason_summary.strip():
            raise ValueError("reason_summary is required for a final issue summary.")
        if not self.fix_reason_summary.strip():
            raise ValueError("fix_reason_summary is required for a final issue summary.")
        return self


class RepairIssueNarrative(BaseModel):
    """Reviewer-authored prose for one primary issue fixed in the current round.

    Line ownership intentionally stays out of this model.  The repair registry
    projects final line fields from the authoritative localizer output after all
    validated code mappings have been applied.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    issue_id: str
    reason_summary: str
    fix_reason_summary: str
    keywords: list[str]

    @field_validator("keywords")
    @classmethod
    def _keywords_are_lexical_terms(cls, value: list[str]) -> list[str]:
        if not 3 <= len(value) <= 6:
            raise ValueError("keywords must contain 3 to 6 items.")
        if any(not item.strip() or item != item.strip() for item in value):
            raise ValueError(
                "keywords must be non-empty and have no surrounding whitespace."
            )
        normalized = [item.casefold() for item in value]
        if len(normalized) != len(set(normalized)):
            raise ValueError("keywords cannot contain duplicates.")
        if any(re.search(r"\bCWE-\d+\b", item, re.IGNORECASE) for item in value):
            raise ValueError("keywords must not contain CWE ids.")
        return value

    @model_validator(mode="after")
    def _narrative_fields_required(self) -> "RepairIssueNarrative":
        if not self.issue_id.strip() or self.issue_id != self.issue_id.strip():
            raise ValueError(
                "issue_id is required without surrounding whitespace for a repair summary."
            )
        if not self.reason_summary.strip():
            raise ValueError("reason_summary is required for a repair summary.")
        if not self.fix_reason_summary.strip():
            raise ValueError("fix_reason_summary is required for a repair summary.")
        return self


class CodeVariantLineMap(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    from_line: LineNumber
    to_lines: list[LineNumber]
    reason: str

    @model_validator(mode="after")
    def _mapping_fields_required(self) -> "CodeVariantLineMap":
        if not self.to_lines:
            raise ValueError("to_lines is required for a line mapping.")
        if len(self.to_lines) != len(set(self.to_lines)):
            raise ValueError("to_lines cannot contain duplicates.")
        if not self.reason.strip():
            raise ValueError("reason is required for a line mapping.")
        return self


class CodeRegionPatch(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    replace_start_line: LineNumber
    replace_end_line: LineNumber
    code: list[str]

    @model_validator(mode="after")
    def _range_is_valid(self) -> "CodeRegionPatch":
        if self.replace_start_line > self.replace_end_line:
            raise ValueError("replace_start_line must be <= replace_end_line.")
        if any("\n" in line or "\r" in line for line in self.code):
            raise ValueError("code items must be single source-code lines.")
        return self


class RejectedCweAlternative(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    cwe_id: str
    reason: str

    @model_validator(mode="after")
    def _alternative_fields_required(self) -> "RejectedCweAlternative":
        if not self.cwe_id.strip():
            raise ValueError("cwe_id is required for a rejected CWE alternative.")
        if not self.reason.strip():
            raise ValueError("reason is required for a rejected CWE alternative.")
        return self


class CweIssueAssignment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    issue_id: str
    cwe_id: str
    evidence_summary: str
    rejected_alternatives: list[RejectedCweAlternative] = Field(
        max_length=CWE_RETRIEVAL_VALIDATOR_MAX_REJECTED_ALTERNATIVES,
    )

    @model_validator(mode="after")
    def _assignment_fields_required(self) -> "CweIssueAssignment":
        if not self.issue_id.strip():
            raise ValueError("issue_id is required for a CWE issue assignment.")
        if not self.cwe_id.strip():
            raise ValueError("cwe_id is required for a CWE issue assignment.")
        if not self.evidence_summary.strip():
            raise ValueError("evidence_summary is required for a CWE issue assignment.")
        return self


class AnnotationState(TypedDict):
    """State shared by the annotation subgraphs."""

    nonvul_assessment_mode: str
    sample: dict[str, Any]
    sample_id: str
    label: bool
    route: Literal["vul_annotation", "nonvul_assessment"]
    workflow_mode: NotRequired[str]
    debug_force_full_trace: NotRequired[bool]
    agent_roles: NotRequired[list[str]]
    evidence_profile: dict[str, Any]
    input_validation: NotRequired[dict[str, Any]]
    contexts: dict[str, Any]
    agent_runs: NotRequired[Annotated[list[dict[str, Any]], operator.add]]
    agent_errors: NotRequired[Annotated[list[dict[str, Any]], operator.add]]
    cwe_classification: NotRequired[dict[str, Any]]
    cwe_retrieval_started_at: NotRequired[str]
    cwe_retrieval_started_monotonic: NotRequired[float]
    cwe_retrieval_queries: NotRequired[list[dict[str, Any]]]
    cwe_lexical_results: NotRequired[dict[str, list[list[Any]]]]
    cwe_semantic_results: NotRequired[dict[str, list[list[Any]]]]
    cwe_graph_results: NotRequired[dict[str, dict[str, Any]]]
    cwe_rerank_results: NotRequired[dict[str, list[list[Any]]]]
    cwe_retrieval_metrics: NotRequired[
        Annotated[list[dict[str, Any]], operator.add]
    ]
    cwe_retrieval_errors: NotRequired[
        Annotated[list[dict[str, Any]], operator.add]
    ]
    annotation_summary: NotRequired[dict[str, Any]]
    repair_state: NotRequired[dict[str, Any]]
    execution: NotRequired[Literal["completed", "error"]]
    decision: NotRequired[
        Literal["accepted", "rejected", "review", "excluded"] | None
    ]
    stop_node: NotRequired[str | None]
    errors: list[dict[str, Any]]


class SecurityProfileDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    decision: Literal["non_vul", "vul", "uncertain"]
    confidence: Confidence
    risk_surface: SecurityRiskSurface
    reason: str

    @model_validator(mode="after")
    def _decision_fields_match(self) -> "SecurityProfileDecision":
        if not self.reason.strip():
            raise ValueError("reason is required for a security profile.")
        if self.decision in {"vul", "uncertain"} and self.risk_surface == "none":
            raise ValueError("vul/uncertain requires risk_surface other than none.")
        return self


class SecurityVerifierDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    decision: Literal["non_vul", "vul", "uncertain"]
    quality: Literal["high", "medium", "low", "reject"]
    risk_surface: SecurityRiskSurface
    focus_lines: list[LineNumber]
    safety_lines: list[LineNumber]
    danger_point: str
    safety_basis: str
    final_reason: str
    reject_reason: str | None

    @model_validator(mode="after")
    def _fields_match_quality(self) -> "SecurityVerifierDecision":
        for name in ("focus_lines", "safety_lines"):
            lines = getattr(self, name)
            if lines != sorted(set(lines)):
                raise ValueError(f"{name} must be sorted and unique.")

        if not self.final_reason.strip():
            raise ValueError("final_reason is required.")

        if self.quality in {"high", "medium"}:
            if self.decision != "non_vul":
                raise ValueError("quality high/medium requires decision=non_vul.")
            if self.risk_surface == "none":
                raise ValueError("quality high/medium requires risk_surface!=none.")
            if not self.focus_lines:
                raise ValueError("quality high/medium requires focus_lines.")
            if not self.safety_lines:
                raise ValueError("quality high/medium requires safety_lines.")
            if not self.danger_point.strip():
                raise ValueError("quality high/medium requires danger_point.")
            if not self.safety_basis.strip():
                raise ValueError("quality high/medium requires safety_basis.")
            if self.reject_reason is not None:
                raise ValueError("quality high/medium requires reject_reason=null.")
        else:
            if not isinstance(self.reject_reason, str) or not self.reject_reason.strip():
                raise ValueError("quality low/reject requires reject_reason.")

        if self.decision in {"vul", "uncertain"} and self.quality != "reject":
            raise ValueError("decision vul/uncertain requires quality=reject.")
        if self.decision == "vul":
            if self.risk_surface == "none":
                raise ValueError("decision=vul requires risk_surface other than none.")
            if not self.focus_lines:
                raise ValueError("decision=vul requires focus_lines.")
            if not self.danger_point.strip():
                raise ValueError("decision=vul requires danger_point.")
            if self.safety_lines:
                raise ValueError("decision=vul requires safety_lines to be empty.")
            if self.safety_basis:
                raise ValueError("decision=vul requires safety_basis to be empty.")
        return self


class CodeEvidenceCheckDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    decision: Literal[
        "vulnerable",
        "non_vulnerable",
        "insufficient_evidence",
        "need_review",
        "invalid_input",
    ]
    findings: list[str]
    evidence_lines: list[CodeEvidenceLine]
    missing_context: list[str]
    reason: str

    @field_validator("findings", "missing_context")
    @classmethod
    def _list_strings_are_present(cls, value: list[str]) -> list[str]:
        if any(not item.strip() for item in value):
            raise ValueError("list items must not be empty.")
        return value

    @field_validator("reason")
    @classmethod
    def _reason_is_present(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("reason must not be empty.")
        return value

    @model_validator(mode="after")
    def _decision_fields_match(self) -> "CodeEvidenceCheckDecision":
        if self.decision == "vulnerable":
            if not self.findings:
                raise ValueError("findings is required when decision=vulnerable.")
            if not self.evidence_lines:
                raise ValueError(
                    "evidence_lines is required when decision=vulnerable."
                )
            if self.missing_context:
                raise ValueError(
                    "missing_context must be empty when decision=vulnerable."
                )
        elif self.decision == "non_vulnerable":
            if self.findings:
                raise ValueError(
                    "findings must be empty when decision=non_vulnerable."
                )
            if self.missing_context:
                raise ValueError(
                    "missing_context must be empty when decision=non_vulnerable."
                )
        elif self.decision == "insufficient_evidence":
            if self.findings:
                raise ValueError(
                    "findings must be empty when decision=insufficient_evidence."
                )
            if not self.missing_context:
                raise ValueError(
                    "missing_context is required when "
                    "decision=insufficient_evidence."
                )
        elif self.decision == "need_review":
            if not self.findings:
                raise ValueError("findings is required when decision=need_review.")
            if not self.evidence_lines:
                raise ValueError(
                    "evidence_lines is required when decision=need_review."
                )
            if not self.missing_context:
                raise ValueError(
                    "missing_context is required when decision=need_review."
                )
        else:
            if self.findings:
                raise ValueError(
                    "findings must be empty when decision=invalid_input."
                )
            if self.evidence_lines:
                raise ValueError(
                    "evidence_lines must be empty when decision=invalid_input."
                )
            if not self.missing_context:
                raise ValueError(
                    "missing_context is required when decision=invalid_input."
                )
        return self


class ContextEvidenceCheckDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    decision: Literal[
        "metadata_supported_by_code",
        "metadata_contradicted_by_code",
        "metadata_unverifiable",
        "metadata_invalid",
    ]
    vulnerability_finding: str | None
    evidence_lines: list[CodeEvidenceLine]
    supported_metadata: list[str]
    unsupported_or_missing_metadata: list[str]
    reason: str

    @field_validator("supported_metadata", "unsupported_or_missing_metadata")
    @classmethod
    def _metadata_items_are_present(cls, value: list[str]) -> list[str]:
        if any(not item.strip() for item in value):
            raise ValueError("metadata claim lists cannot contain empty items.")
        return value

    @model_validator(mode="after")
    def _decision_fields_match(self) -> "ContextEvidenceCheckDecision":
        if self.vulnerability_finding is not None:
            if not self.vulnerability_finding.strip():
                raise ValueError("vulnerability_finding cannot be empty.")
        if not self.reason.strip():
            raise ValueError("reason is required for a context evidence decision.")
        if self.decision == "metadata_supported_by_code":
            if self.vulnerability_finding is None:
                raise ValueError(
                    "metadata_supported_by_code requires vulnerability_finding."
                )
            if not self.evidence_lines:
                raise ValueError(
                    "metadata_supported_by_code requires evidence_lines."
                )
            if not self.supported_metadata:
                raise ValueError(
                    "metadata_supported_by_code requires supported_metadata."
                )
        elif self.decision in {
            "metadata_contradicted_by_code",
            "metadata_unverifiable",
        }:
            if self.vulnerability_finding is not None:
                raise ValueError(
                    f"{self.decision} requires vulnerability_finding=null."
                )
            if not self.unsupported_or_missing_metadata:
                raise ValueError(
                    f"{self.decision} requires unsupported or missing metadata."
                )
            if (
                self.decision == "metadata_contradicted_by_code"
                and not self.evidence_lines
            ):
                raise ValueError(
                    "metadata_contradicted_by_code requires evidence_lines."
                )
        else:
            if self.vulnerability_finding is not None:
                raise ValueError(
                    "metadata_invalid requires vulnerability_finding=null."
                )
            if self.evidence_lines:
                raise ValueError("metadata_invalid requires evidence_lines=[].")
            if self.supported_metadata:
                raise ValueError("metadata_invalid requires supported_metadata=[].")
            if not self.unsupported_or_missing_metadata:
                raise ValueError(
                    "metadata_invalid requires a specific invalid metadata item."
                )
        return self


class VerificationReasonIssue(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    summary: str
    issue: str

    @model_validator(mode="after")
    def _issue_text_is_present(self) -> "VerificationReasonIssue":
        if not self.summary.strip():
            raise ValueError("summary is required for a verification issue.")
        if not self.issue.strip():
            raise ValueError("issue is required for a verification issue.")
        return self


class EvidenceReviewDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    decision: Literal[
        "vulnerable",
        "non_vulnerable",
        "insufficient_evidence",
        "need_review",
        "invalid_input",
    ]
    reason: str | list[VerificationReasonIssue]

    @model_validator(mode="after")
    def _reason_matches_decision(self) -> "EvidenceReviewDecision":
        if isinstance(self.reason, str) and not self.reason.strip():
            raise ValueError("reason is required for vulnerability verification.")
        if isinstance(self.reason, list) and not self.reason:
            raise ValueError("reason issue list cannot be empty.")
        if self.decision in {"vulnerable", "need_review"}:
            if not isinstance(self.reason, list):
                raise ValueError(
                    f"reason must be an issue list when decision={self.decision}."
                )
        elif not isinstance(self.reason, str):
            raise ValueError(
                f"reason must be a string when decision={self.decision}."
            )
        return self


class LineLocalizationDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    issues: list[LocalizedIssue]

    @model_validator(mode="after")
    def _issues_are_required(self) -> "LineLocalizationDecision":
        if not self.issues:
            raise ValueError("issues is required for causal localization.")
        issue_ids = [item.issue_id for item in self.issues]
        if len(issue_ids) != len(set(issue_ids)):
            raise ValueError("issues cannot contain duplicate issue_id values.")
        return self


class PatchGenerationDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    patched_regions: list[CodeRegionPatch]

    @model_validator(mode="after")
    def _patch_fields_required(self) -> "PatchGenerationDecision":
        if not self.patched_regions:
            raise ValueError("patched_regions is required.")
        previous_end = 0
        for region in self.patched_regions:
            if region.replace_start_line <= previous_end:
                raise ValueError("patched_regions must be ordered and non-overlapping.")
            previous_end = region.replace_end_line
        return self


class RepairFinalSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    issues: list[RepairIssueReport]

    @model_validator(mode="after")
    def _summary_has_issues(self) -> "RepairFinalSummary":
        if not self.issues:
            raise ValueError("final_summary.issues is required.")
        issue_ids = [item.issue_id for item in self.issues]
        if len(issue_ids) != len(set(issue_ids)):
            raise ValueError("final_summary.issues cannot contain duplicate issue ids.")
        return self


class RepairReviewDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    decision: Literal["accept", "retry_patch", "retry_localization", "need_review"]
    fixed_issue_ids: list[str]
    remaining_issues: list[LocalizedIssue]
    localization_requests: list[VerificationReasonIssue]
    merge_regions: list[CodeRegionPatch]
    line_mapping: list[CodeVariantLineMap]
    feedback: str | None
    fixed_issue_summaries: list[RepairIssueNarrative]

    @model_validator(mode="after")
    def _decision_fields_match(self) -> "RepairReviewDecision":
        if any(not item.strip() for item in self.fixed_issue_ids):
            raise ValueError("fixed_issue_ids cannot contain empty values.")
        if any(item != item.strip() for item in self.fixed_issue_ids):
            raise ValueError(
                "fixed_issue_ids must be preserved without surrounding whitespace."
            )
        previous_end = 0
        for region in self.merge_regions:
            if region.replace_start_line <= previous_end:
                raise ValueError("merge_regions must be ordered and non-overlapping.")
            previous_end = region.replace_end_line
        remaining_ids = [item.issue_id for item in self.remaining_issues]
        if len(remaining_ids) != len(set(remaining_ids)):
            raise ValueError("remaining_issues cannot contain duplicate issue ids.")
        summary_ids = [item.issue_id for item in self.fixed_issue_summaries]
        if len(summary_ids) != len(set(summary_ids)):
            raise ValueError("fixed_issue_summaries cannot contain duplicate issue ids.")
        if not set(summary_ids).issubset(set(self.fixed_issue_ids)):
            raise ValueError(
                "fixed_issue_summaries may only describe ids in fixed_issue_ids."
            )
        mapping_sources = [item.from_line for item in self.line_mapping]
        if len(mapping_sources) != len(set(mapping_sources)):
            raise ValueError("line_mapping cannot repeat from_line values.")
        if self.decision == "accept":
            if self.remaining_issues:
                raise ValueError("remaining_issues must be empty when decision=accept.")
            if self.localization_requests:
                raise ValueError(
                    "localization_requests must be empty when decision=accept."
                )
            if not self.fixed_issue_ids:
                raise ValueError("fixed_issue_ids is required when decision=accept.")
            if self.merge_regions or self.line_mapping:
                if self.fixed_issue_summaries:
                    raise ValueError(
                        "minor acceptance must not rewrite primary issue summaries."
                    )
            elif set(summary_ids) != set(self.fixed_issue_ids):
                raise ValueError(
                    "primary acceptance requires one fixed_issue_summaries item "
                    "for every fixed_issue_id."
                )
            if self.feedback is not None:
                raise ValueError("feedback must be null when decision=accept.")
        else:
            if self.merge_regions:
                raise ValueError("merge_regions is only allowed when decision=accept.")
            if not self.feedback:
                raise ValueError(
                    "feedback is required for retry_patch/retry_localization/need_review."
                )
            if not self.feedback.strip():
                raise ValueError(
                    "feedback is required for retry_patch/retry_localization/need_review."
                )
            if self.line_mapping:
                raise ValueError("line_mapping is only allowed when decision=accept.")
            if self.decision == "need_review" and self.fixed_issue_ids:
                raise ValueError("fixed_issue_ids is not allowed for need_review.")
            if self.decision == "need_review" and self.remaining_issues:
                raise ValueError("remaining_issues is not allowed for need_review.")
            if self.decision == "need_review" and self.localization_requests:
                raise ValueError("localization_requests is not allowed for need_review.")
            if self.decision == "need_review" and self.fixed_issue_summaries:
                raise ValueError(
                    "fixed_issue_summaries is not allowed for need_review."
                )
            if self.decision == "retry_patch":
                if not self.remaining_issues:
                    raise ValueError(
                        "remaining_issues is required when asking for another patch."
                    )
                if self.localization_requests:
                    raise ValueError(
                        "localization_requests is only for retry_localization."
                    )
                if set(summary_ids) != set(self.fixed_issue_ids):
                    raise ValueError(
                        "retry_patch requires summaries for exactly the primary "
                        "issues fixed in this round."
                    )
            if self.decision == "retry_localization":
                if not self.fixed_issue_ids:
                    raise ValueError(
                        "fixed_issue_ids is required for retry_localization."
                    )
                if not self.localization_requests:
                    raise ValueError(
                        "localization_requests is required for retry_localization."
                    )
                if self.remaining_issues:
                    raise ValueError(
                        "remaining_issues must be empty for retry_localization."
                    )
                if set(summary_ids) not in (set(), set(self.fixed_issue_ids)):
                    raise ValueError(
                        "retry_localization summaries must be empty in minor mode "
                        "or cover every fixed primary issue."
                    )
        if len(self.fixed_issue_ids) != len(set(self.fixed_issue_ids)):
            raise ValueError("fixed_issue_ids cannot contain duplicates.")
        return self


class ToolCallTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: str
    request: dict[str, Any] = Field(default_factory=dict)
    response: dict[str, Any] = Field(default_factory=dict)


class CwePathValidation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["pass", "need_review", "fail", "not_checked"] = "not_checked"
    selected_cwe: str | None = None
    decision_path: list[str] = Field(default_factory=list)
    path_source: Literal[
        "current_path",
        "preview_cwe_path",
        "visible_node_shortest_path",
        "not_visible",
        "none",
    ] = "none"
    warnings: list[str] = Field(default_factory=list)
    validated_cwes: dict[str, dict[str, Any]] = Field(default_factory=dict)
    issue_cwe_validations: dict[str, dict[str, Any]] = Field(default_factory=dict)


class CweCandidateValidationDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    decision: Literal["stop", "need_review"]
    cwe_id: str | None
    confidence: Confidence
    issue_cwes: list[CweIssueAssignment]
    method: Literal["traversal", "retrieval"]
    gate_status: Literal["pass", "need_review", "fail", "not_checked"]

    @model_validator(mode="after")
    def _issue_cwes_required_for_stop(self) -> "CweCandidateValidationDecision":
        issue_ids = [item.issue_id for item in self.issue_cwes]
        if len(issue_ids) != len(set(issue_ids)):
            raise ValueError("issue_cwes cannot contain duplicate issue_id values.")
        if self.method == "retrieval":
            expected_gate = "pass" if self.decision == "stop" else "need_review"
            if self.gate_status != expected_gate:
                raise ValueError(
                    "retrieval gate_status must be "
                    f"{expected_gate!r} when decision={self.decision!r}."
                )
        elif self.decision == "need_review":
            if self.cwe_id is not None:
                raise ValueError("traversal need_review requires cwe_id=null.")
            if self.confidence != "low":
                raise ValueError("traversal need_review requires confidence=low.")
            if self.issue_cwes:
                raise ValueError("traversal need_review requires issue_cwes=[].")
            if self.gate_status != "not_checked":
                raise ValueError(
                    "traversal need_review requires gate_status=not_checked."
                )
        if self.decision == "stop":
            if not (self.cwe_id and self.cwe_id.strip()):
                raise ValueError("cwe_id is required when decision=stop.")
            if not self.issue_cwes:
                raise ValueError("issue_cwes is required when decision=stop.")
            issue_cwes = {issue.cwe_id for issue in self.issue_cwes}
            if self.cwe_id not in issue_cwes:
                raise ValueError("cwe_id must match at least one issue_cwes item.")
            if self.method == "traversal":
                if self.confidence == "low":
                    raise ValueError("traversal stop requires high/medium confidence.")
                if self.gate_status != "not_checked":
                    raise ValueError("traversal stop requires gate_status=not_checked.")
        return self


class AnnotationTraceDigest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    accepted_sources: list[str] = Field(default_factory=list)
    rejected_sources: list[str] = Field(default_factory=list)
    final_line_basis: list[EvidenceLine] = Field(default_factory=list)
    final_cwe_basis: list[str] = Field(default_factory=list)
    unresolved_risks: list[str] = Field(default_factory=list)


class AnnotationSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["accept", "needs_review", "unsupported"]
    final_lines: list[LineNumber] = Field(default_factory=list)
    final_cwe_id: list[str] = Field(default_factory=list)
    line_confidence: Confidence | None = None
    cwe_confidence: Confidence | None = None
    reason: str
    trace_digest: AnnotationTraceDigest = Field(default_factory=AnnotationTraceDigest)

    @model_validator(mode="after")
    def _final_fields_match_status(self) -> "AnnotationSummary":
        if self.status == "accept":
            if not self.final_lines:
                raise ValueError("final_lines is required when status=accept.")
            if not self.final_cwe_id:
                raise ValueError("final_cwe_id is required when status=accept.")
            if self.line_confidence is None:
                raise ValueError("line_confidence is required when status=accept.")
            if self.cwe_confidence is None:
                raise ValueError("cwe_confidence is required when status=accept.")
        return self


def response_schema_for_role(role: str) -> type[BaseModel]:
    mapping: dict[str, type[BaseModel]] = {
        "security_profiler": SecurityProfileDecision,
        "security_verifier": SecurityVerifierDecision,
        "code_evidence_checker": CodeEvidenceCheckDecision,
        "context_evidence_checker": ContextEvidenceCheckDecision,
        "evidence_reviewer": EvidenceReviewDecision,
        "line_localizer": LineLocalizationDecision,
        "patch_generator": PatchGenerationDecision,
        "repair_reviewer": RepairReviewDecision,
        "cwe_candidate_validator": CweCandidateValidationDecision,
    }
    try:
        return mapping[role]
    except KeyError as exc:
        raise KeyError(f"Unknown agent role for structured response schema: {role}") from exc
