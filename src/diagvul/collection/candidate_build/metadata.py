"""Strict metadata claims backed by immutable CVE and NVD artifacts."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any, Mapping

from diagvul.collection.candidate_build.logical_loader import ReconciliationCveRecord
from diagvul.collection.evidence import ArtifactRef
from diagvul.collection.source.loader import AcquisitionReader, SourceMaterial


_CWE_TOKEN = re.compile(r"(?<![A-Za-z0-9_-])CWE-([1-9][0-9]*)(?![A-Za-z0-9_-])")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_CLAIM_SOURCES = frozenset({"cna", "nvd"})


def _cwe_sort_key(cwe_id: str) -> tuple[int, str]:
    return int(cwe_id.removeprefix("CWE-")), cwe_id


@dataclass(frozen=True, slots=True)
class CweClaim:
    """One CWE identifier asserted by one immutable upstream artifact."""

    cwe_id: str
    source: str
    artifact_sha256: str

    def __post_init__(self) -> None:
        if not _CWE_TOKEN.fullmatch(self.cwe_id):
            raise ValueError(f"Invalid CWE claim identifier: {self.cwe_id!r}.")
        if self.source not in _CLAIM_SOURCES:
            raise ValueError(f"Invalid CWE claim source: {self.source!r}.")
        if not _SHA256.fullmatch(self.artifact_sha256):
            raise ValueError("CWE claim artifact SHA-256 is invalid.")

    def to_dict(self) -> dict[str, str]:
        return {
            "cwe_id": self.cwe_id,
            "source": self.source,
            "artifact_sha256": self.artifact_sha256,
        }


@dataclass(frozen=True, slots=True)
class DescriptionClaim:
    """One deterministic description selected from frozen upstream evidence."""

    description: str
    description_source: str
    description_artifact_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("Description claim must be a non-empty string.")
        if self.description != self.description.strip():
            raise ValueError("Description claim must use its normalized upstream value.")
        if self.description_source not in _CLAIM_SOURCES:
            raise ValueError(
                f"Invalid description claim source: {self.description_source!r}."
            )
        if not _SHA256.fullmatch(self.description_artifact_sha256):
            raise ValueError("Description claim artifact SHA-256 is invalid.")

    def to_dict(self) -> dict[str, str]:
        return {
            "description": self.description,
            "description_source": self.description_source,
            "description_artifact_sha256": self.description_artifact_sha256,
        }


@dataclass(frozen=True, slots=True)
class MetadataClaims:
    """Description and CWE claims reproduced only from frozen raw evidence."""

    description: str
    description_source: str
    description_artifact_sha256: str
    cwe_ids: tuple[str, ...]
    cwe_claims: tuple[CweClaim, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("Metadata description must be a non-empty string.")
        if self.description != self.description.strip():
            raise ValueError("Metadata description must use its normalized upstream value.")
        if self.description_source not in _CLAIM_SOURCES:
            raise ValueError(
                f"Invalid metadata description source: {self.description_source!r}."
            )
        if not _SHA256.fullmatch(self.description_artifact_sha256):
            raise ValueError("Description artifact SHA-256 is invalid.")
        if not isinstance(self.cwe_ids, tuple):
            raise ValueError("Metadata cwe_ids must be a tuple.")
        expected_ids = tuple(sorted(set(self.cwe_ids), key=_cwe_sort_key))
        if self.cwe_ids != expected_ids:
            raise ValueError("Metadata cwe_ids must be canonical, sorted, and unique.")
        if not isinstance(self.cwe_claims, tuple) or any(
            not isinstance(claim, CweClaim) for claim in self.cwe_claims
        ):
            raise ValueError("Metadata cwe_claims must contain CweClaim values.")
        expected_claims = tuple(
            sorted(
                set(self.cwe_claims),
                key=lambda claim: (
                    _cwe_sort_key(claim.cwe_id),
                    0 if claim.source == "cna" else 1,
                    claim.artifact_sha256,
                ),
            )
        )
        if self.cwe_claims != expected_claims:
            raise ValueError("Metadata cwe_claims must be canonical, sorted, and unique.")
        if set(self.cwe_ids) != {claim.cwe_id for claim in self.cwe_claims}:
            raise ValueError("Metadata cwe_ids do not match cwe_claims.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "description": self.description,
            "description_source": self.description_source,
            "description_artifact_sha256": self.description_artifact_sha256,
            "cwe_ids": list(self.cwe_ids),
            "cwe_claims": [claim.to_dict() for claim in self.cwe_claims],
        }


def _artifact_sha256(reference: Any, field: str) -> str:
    if not isinstance(reference, ArtifactRef):
        raise ValueError(f"{field} must be an ArtifactRef.")
    reference.validate()
    if reference.media_type != "application/json" or reference.encoding != "utf-8":
        raise ValueError(f"{field} must be a UTF-8 JSON artifact.")
    return reference.sha256


def _read_json_artifact(
    reader: AcquisitionReader,
    reference: ArtifactRef,
    *,
    field: str,
) -> Mapping[str, Any]:
    _artifact_sha256(reference, field)
    try:
        value = json.loads(reader.store.read_text(reference))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{field} is not valid JSON.") from exc
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} JSON root must be an object.")
    return value


def _english_description(items: Any, *, field: str) -> str | None:
    if items is None:
        return None
    if not isinstance(items, list):
        raise ValueError(f"{field} must be an array.")
    exact: list[str] = []
    regional: list[str] = []
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ValueError(f"{field}[{index}] must be an object.")
        language = item.get("lang")
        value = item.get("value")
        if not isinstance(language, str) or not isinstance(value, str):
            raise ValueError(f"{field}[{index}] has invalid lang/value fields.")
        normalized = value.strip()
        if not normalized:
            continue
        if language.lower() == "en":
            exact.append(normalized)
        elif language.lower().startswith("en-"):
            regional.append(normalized)
    selected = exact or regional
    unique = list(dict.fromkeys(selected))
    if len(unique) > 1:
        raise ValueError(f"{field} contains multiple distinct English descriptions.")
    return unique[0] if unique else None


def _cna_container(record: Mapping[str, Any], cve_id: str) -> Mapping[str, Any]:
    metadata = record.get("cveMetadata")
    if not isinstance(metadata, Mapping) or metadata.get("cveId") != cve_id:
        raise ValueError(f"CVE record identity mismatch for {cve_id}.")
    containers = record.get("containers")
    if not isinstance(containers, Mapping):
        raise ValueError(f"CVE record has no containers object: {cve_id}.")
    cna = containers.get("cna")
    if not isinstance(cna, Mapping):
        raise ValueError(f"CVE record has no CNA container: {cve_id}.")
    return cna


def _nvd_record_identity(record: Mapping[str, Any], cve_id: str) -> None:
    if record.get("id") != cve_id:
        raise ValueError(f"NVD record identity mismatch for {cve_id}.")


def _extract_cwe_tokens(value: str) -> set[str]:
    return {f"CWE-{int(match.group(1))}" for match in _CWE_TOKEN.finditer(value)}


def _cna_cwe_ids(cna: Mapping[str, Any], cve_id: str) -> set[str]:
    problem_types = cna.get("problemTypes")
    if problem_types is None:
        return set()
    if not isinstance(problem_types, list):
        raise ValueError(f"{cve_id}.containers.cna.problemTypes must be an array.")
    result: set[str] = set()
    for type_index, problem_type in enumerate(problem_types):
        if not isinstance(problem_type, Mapping):
            raise ValueError(
                f"{cve_id}.containers.cna.problemTypes[{type_index}] must be an object."
            )
        descriptions = problem_type.get("descriptions")
        if descriptions is None:
            continue
        if not isinstance(descriptions, list):
            raise ValueError(
                f"{cve_id}.containers.cna.problemTypes[{type_index}].descriptions "
                "must be an array."
            )
        for description_index, description in enumerate(descriptions):
            if not isinstance(description, Mapping):
                raise ValueError(
                    f"{cve_id}.containers.cna.problemTypes[{type_index}]."
                    f"descriptions[{description_index}] must be an object."
                )
            for field_name in ("cweId", "description"):
                value = description.get(field_name)
                if value is None:
                    continue
                if not isinstance(value, str):
                    raise ValueError(
                        f"{cve_id} CNA problem type {field_name} must be a string."
                    )
                result.update(_extract_cwe_tokens(value))
    return result


def _nvd_cwe_ids(record: Mapping[str, Any], cve_id: str) -> set[str]:
    weaknesses = record.get("weaknesses")
    if weaknesses is None:
        return set()
    if not isinstance(weaknesses, list):
        raise ValueError(f"{cve_id}.weaknesses must be an array.")
    result: set[str] = set()
    for weakness_index, weakness in enumerate(weaknesses):
        if not isinstance(weakness, Mapping):
            raise ValueError(f"{cve_id}.weaknesses[{weakness_index}] must be an object.")
        descriptions = weakness.get("description")
        if descriptions is None:
            continue
        if not isinstance(descriptions, list):
            raise ValueError(
                f"{cve_id}.weaknesses[{weakness_index}].description must be an array."
            )
        for description_index, description in enumerate(descriptions):
            if not isinstance(description, Mapping):
                raise ValueError(
                    f"{cve_id}.weaknesses[{weakness_index}]."
                    f"description[{description_index}] must be an object."
                )
            value = description.get("value")
            if value is None:
                continue
            if not isinstance(value, str):
                raise ValueError(f"{cve_id} NVD weakness value must be a string.")
            result.update(_extract_cwe_tokens(value))
    return result


def _nvd_artifact(
    reader: AcquisitionReader, cve_id: str
) -> ArtifactRef | None:
    artifacts = getattr(reader, "_nvd_artifacts", None)
    if not isinstance(artifacts, Mapping):
        raise ValueError("AcquisitionReader NVD artifact index is unavailable or invalid.")
    reference = artifacts.get(cve_id)
    if reference is None:
        return None
    _artifact_sha256(reference, f"NVD artifact for {cve_id}")
    return reference


@dataclass(frozen=True, slots=True)
class _AcquisitionMetadata:
    cve_id: str
    cna_reference: ArtifactRef
    cna: Mapping[str, Any]
    cna_cwe_ids: frozenset[str]
    nvd_reference: ArtifactRef | None
    nvd_record: Mapping[str, Any] | None
    nvd_cwe_ids: frozenset[str]
    description_claim: DescriptionClaim


def _load_acquisition_metadata(
    manifest: Any,
    reader: AcquisitionReader,
) -> _AcquisitionMetadata:
    cve_id = getattr(manifest, "cve_id", None)
    if not isinstance(cve_id, str) or not cve_id:
        raise ValueError("Evidence manifest CVE identity is invalid.")
    cna_reference = getattr(manifest, "cve_record_artifact", None)
    cna_record = _read_json_artifact(
        reader,
        cna_reference,
        field=f"CVE artifact for {cve_id}",
    )
    cna = _cna_container(cna_record, cve_id)
    cna_description = _english_description(
        cna.get("descriptions"),
        field=f"{cve_id}.containers.cna.descriptions",
    )
    cna_cwe_ids = frozenset(_cna_cwe_ids(cna, cve_id))

    nvd_reference = _nvd_artifact(reader, cve_id)
    nvd_record: Mapping[str, Any] | None = None
    nvd_description: str | None = None
    nvd_cwe_ids: frozenset[str] = frozenset()
    if nvd_reference is not None:
        nvd_record = _read_json_artifact(
            reader,
            nvd_reference,
            field=f"NVD artifact for {cve_id}",
        )
        _nvd_record_identity(nvd_record, cve_id)
        nvd_description = _english_description(
            nvd_record.get("descriptions"),
            field=f"{cve_id}.descriptions",
        )
        nvd_cwe_ids = frozenset(_nvd_cwe_ids(nvd_record, cve_id))

    if cna_description is not None:
        description_claim = DescriptionClaim(
            description=cna_description,
            description_source="cna",
            description_artifact_sha256=cna_reference.sha256,
        )
    elif nvd_description is not None and nvd_reference is not None:
        description_claim = DescriptionClaim(
            description=nvd_description,
            description_source="nvd",
            description_artifact_sha256=nvd_reference.sha256,
        )
    else:
        raise ValueError(
            f"Neither CNA nor NVD provides an English description for {cve_id}."
        )

    return _AcquisitionMetadata(
        cve_id=cve_id,
        cna_reference=cna_reference,
        cna=cna,
        cna_cwe_ids=cna_cwe_ids,
        nvd_reference=nvd_reference,
        nvd_record=nvd_record,
        nvd_cwe_ids=nvd_cwe_ids,
        description_claim=description_claim,
    )


def extract_acquisition_description(
    manifest: Any,
    reader: AcquisitionReader,
) -> DescriptionClaim:
    """Reproduce the description carried by one acquisition manifest.

    This deliberately uses the acquisition CVE artifact, not reconciliation.
    It lets audits validate historical ``SourceMaterial`` fields even when the
    authoritative CNA description has since changed in the frozen rollup
    reconciliation snapshot.
    """

    return _load_acquisition_metadata(manifest, reader).description_claim


def _authoritative_cna(
    acquisition: _AcquisitionMetadata,
    reconciliation: ReconciliationCveRecord | None,
) -> tuple[Mapping[str, Any], str]:
    if reconciliation is None:
        return acquisition.cna, acquisition.cna_reference.sha256
    if not isinstance(reconciliation, ReconciliationCveRecord):
        raise ValueError("reconciliation must be a ReconciliationCveRecord.")
    if reconciliation.cve_id != acquisition.cve_id:
        raise ValueError(
            f"Reconciliation CVE identity mismatch for {acquisition.cve_id}."
        )
    if (
        not _SHA256.fullmatch(reconciliation.sha256)
        or type(reconciliation.size) is not int
        or reconciliation.size < 1
        or not isinstance(reconciliation.record, Mapping)
    ):
        raise ValueError(
            f"Reconciliation descriptor is invalid for {acquisition.cve_id}."
        )
    metadata = reconciliation.record.get("cveMetadata")
    if not isinstance(metadata, Mapping) or metadata.get("state") != "PUBLISHED":
        raise ValueError(
            f"Reconciliation CVE is not PUBLISHED: {acquisition.cve_id}."
        )
    return (
        _cna_container(reconciliation.record, acquisition.cve_id),
        reconciliation.sha256,
    )


def _metadata_claims_from_acquisition(
    acquisition: _AcquisitionMetadata,
    *,
    reconciliation: ReconciliationCveRecord | None,
) -> MetadataClaims:
    """Build final claims after the acquisition artifacts have been verified."""

    cve_id = acquisition.cve_id
    cna, cna_artifact_sha256 = _authoritative_cna(acquisition, reconciliation)
    cna_description = _english_description(
        cna.get("descriptions"),
        field=f"{cve_id}.containers.cna.descriptions",
    )
    if cna_description is not None:
        description = cna_description
        description_source = "cna"
        description_artifact_sha256 = cna_artifact_sha256
    elif (
        acquisition.nvd_record is not None
        and acquisition.nvd_reference is not None
    ):
        nvd_description = _english_description(
            acquisition.nvd_record.get("descriptions"),
            field=f"{cve_id}.descriptions",
        )
        if nvd_description is None:
            raise ValueError(
                f"Neither current CNA nor acquisition NVD provides an English "
                f"description for {cve_id}."
            )
        description = nvd_description
        description_source = "nvd"
        description_artifact_sha256 = acquisition.nvd_reference.sha256
    else:
        raise ValueError(
            f"Neither current CNA nor acquisition NVD provides an English "
            f"description for {cve_id}."
        )

    claims: set[CweClaim] = {
        CweClaim(cwe_id, "cna", cna_artifact_sha256)
        for cwe_id in _cna_cwe_ids(cna, cve_id)
    }
    if acquisition.nvd_reference is not None:
        claims.update(
            CweClaim(cwe_id, "nvd", acquisition.nvd_reference.sha256)
            for cwe_id in acquisition.nvd_cwe_ids
        )
    ordered_claims = tuple(
        sorted(
            claims,
            key=lambda claim: (
                _cwe_sort_key(claim.cwe_id),
                0 if claim.source == "cna" else 1,
                claim.artifact_sha256,
            ),
        )
    )
    cwe_ids = tuple(
        sorted({claim.cwe_id for claim in ordered_claims}, key=_cwe_sort_key)
    )
    return MetadataClaims(
        description=description,
        description_source=description_source,
        description_artifact_sha256=description_artifact_sha256,
        cwe_ids=cwe_ids,
        cwe_claims=ordered_claims,
    )


def extract_metadata_claims_from_manifest(
    manifest: Any,
    reader: AcquisitionReader,
    *,
    reconciliation: ReconciliationCveRecord | None = None,
) -> MetadataClaims:
    """Reproduce final claims without loading a source file or patch.

    This audit-oriented entry point still verifies the immutable acquisition CVE
    and NVD artifacts and the current reconciliation record.  It intentionally
    does not validate ``SourceMaterial.description`` because no source material is
    supplied.
    """

    acquisition = _load_acquisition_metadata(manifest, reader)
    return _metadata_claims_from_acquisition(
        acquisition,
        reconciliation=reconciliation,
    )


def extract_metadata_claims(
    material: SourceMaterial,
    reader: AcquisitionReader,
    *,
    reconciliation: ReconciliationCveRecord | None = None,
) -> MetadataClaims:
    """Reproduce description and CWE metadata from frozen upstream artifacts.

    No description or CWE is inferred from source code, a patch, or a model.
    ``material`` must still exactly reproduce its acquisition-time CNA-first,
    NVD-fallback description.  When ``reconciliation`` is supplied, however,
    final CNA description/CWE claims come from that exact current CVE List Git
    object; NVD fallback/claims remain tied to the acquisition NVD artifact.
    """

    cve_id = material.manifest.cve_id
    if material.task.cve_id != cve_id:
        raise ValueError("Source material task/manifest CVE identity mismatch.")
    acquisition = _load_acquisition_metadata(material.manifest, reader)
    acquisition_description = acquisition.description_claim
    if material.description != acquisition_description.description:
        raise ValueError(f"Source material description mismatch for {cve_id}.")
    if material.description_source != acquisition_description.description_source:
        raise ValueError(f"Source material description source mismatch for {cve_id}.")

    return _metadata_claims_from_acquisition(
        acquisition,
        reconciliation=reconciliation,
    )


__all__ = [
    "CweClaim",
    "DescriptionClaim",
    "MetadataClaims",
    "extract_acquisition_description",
    "extract_metadata_claims",
    "extract_metadata_claims_from_manifest",
]
