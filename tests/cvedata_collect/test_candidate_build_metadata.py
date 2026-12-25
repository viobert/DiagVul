from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from diagvul.collection.candidate_build.metadata import (
    CweClaim,
    DescriptionClaim,
    extract_acquisition_description,
    extract_metadata_claims,
    extract_metadata_claims_from_manifest,
)
from diagvul.collection.candidate_build.logical_loader import ReconciliationCveRecord
from diagvul.collection.evidence import ArtifactRef


_CVE_ID = "CVE-2026-12345"
_CNA_SHA = "a" * 64
_NVD_SHA = "b" * 64
_RECONCILIATION_SHA = "c" * 64


def _artifact(sha256: str, payload: dict[str, Any]) -> ArtifactRef:
    encoded = json.dumps(payload).encode("utf-8")
    return ArtifactRef(
        sha256=sha256,
        size=len(encoded),
        media_type="application/json",
        encoding="utf-8",
    )


def _cna_record(
    *,
    description: str | None = "CNA description",
    problem_types: list[dict[str, Any]] | None = None,
    cve_id: str = _CVE_ID,
) -> dict[str, Any]:
    cna: dict[str, Any] = {
        "descriptions": (
            [] if description is None else [{"lang": "en", "value": description}]
        )
    }
    if problem_types is not None:
        cna["problemTypes"] = problem_types
    return {
        "cveMetadata": {"cveId": cve_id},
        "containers": {"cna": cna},
    }


def _nvd_record(
    *,
    description: str | None = "NVD description",
    weaknesses: list[dict[str, Any]] | None = None,
    cve_id: str = _CVE_ID,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "id": cve_id,
        "descriptions": (
            [] if description is None else [{"lang": "en", "value": description}]
        ),
    }
    if weaknesses is not None:
        result["weaknesses"] = weaknesses
    return result


def _material_and_reader(
    cna_record: dict[str, Any],
    *,
    material_description: str,
    material_source: str,
    nvd_record: dict[str, Any] | None,
):
    cna_ref = _artifact(_CNA_SHA, cna_record)
    payloads = {_CNA_SHA: json.dumps(cna_record)}
    nvd_artifacts: dict[str, ArtifactRef] = {}
    if nvd_record is not None:
        nvd_ref = _artifact(_NVD_SHA, nvd_record)
        nvd_artifacts[_CVE_ID] = nvd_ref
        payloads[_NVD_SHA] = json.dumps(nvd_record)

    class Store:
        def __init__(self) -> None:
            self.reads: list[str] = []

        def read_text(self, reference: ArtifactRef) -> str:
            self.reads.append(reference.sha256)
            return payloads[reference.sha256]

    material = SimpleNamespace(
        task=SimpleNamespace(cve_id=_CVE_ID),
        manifest=SimpleNamespace(
            cve_id=_CVE_ID,
            cve_record_artifact=cna_ref,
        ),
        description=material_description,
        description_source=material_source,
    )
    reader = SimpleNamespace(store=Store(), _nvd_artifacts=nvd_artifacts)
    return material, reader


def _reconciliation(
    record: dict[str, Any],
    *,
    sha256: str = _RECONCILIATION_SHA,
) -> ReconciliationCveRecord:
    record = json.loads(json.dumps(record))
    record["dataType"] = "CVE_RECORD"
    record["cveMetadata"]["state"] = "PUBLISHED"
    payload = json.dumps(record).encode("utf-8")
    return ReconciliationCveRecord(
        cve_id=_CVE_ID,
        snapshot_sha="d" * 40,
        record_path=f"cves/2026/12xxx/{_CVE_ID}.json",
        sha256=sha256,
        size=len(payload),
        record=record,
    )


def test_extract_metadata_claims_prefers_exact_cna_description() -> None:
    material, reader = _material_and_reader(
        _cna_record(description="Authoritative CNA description"),
        material_description="Authoritative CNA description",
        material_source="cna",
        nvd_record=_nvd_record(description="Different NVD description"),
    )

    claims = extract_metadata_claims(material, reader)

    assert claims.description == "Authoritative CNA description"
    assert claims.description_source == "cna"
    assert claims.description_artifact_sha256 == _CNA_SHA
    assert reader.store.reads == [_CNA_SHA, _NVD_SHA]


def test_extract_acquisition_description_reproduces_historical_material() -> None:
    material, reader = _material_and_reader(
        _cna_record(description="Historical CNA description"),
        material_description="Historical CNA description",
        material_source="cna",
        nvd_record=_nvd_record(description="NVD description"),
    )

    claim = extract_acquisition_description(material.manifest, reader)

    assert claim == DescriptionClaim(
        description="Historical CNA description",
        description_source="cna",
        description_artifact_sha256=_CNA_SHA,
    )


def test_reconciliation_cna_replaces_historical_description_and_cwe() -> None:
    material, reader = _material_and_reader(
        _cna_record(
            description="Historical CNA description",
            problem_types=[
                {"descriptions": [{"lang": "en", "cweId": "CWE-79"}]}
            ],
        ),
        material_description="Historical CNA description",
        material_source="cna",
        nvd_record=_nvd_record(
            description="Acquisition NVD description",
            weaknesses=[
                {"description": [{"lang": "en", "value": "CWE-89"}]}
            ],
        ),
    )
    reconciliation = _reconciliation(
        _cna_record(
            description="Current authoritative CNA description",
            problem_types=[
                {"descriptions": [{"lang": "en", "cweId": "CWE-22"}]}
            ],
        )
    )

    claims = extract_metadata_claims(
        material,
        reader,
        reconciliation=reconciliation,
    )

    assert claims.description == "Current authoritative CNA description"
    assert claims.description_source == "cna"
    assert claims.description_artifact_sha256 == _RECONCILIATION_SHA
    assert claims.cwe_ids == ("CWE-22", "CWE-89")
    assert claims.cwe_claims == (
        CweClaim("CWE-22", "cna", _RECONCILIATION_SHA),
        CweClaim("CWE-89", "nvd", _NVD_SHA),
    )

    manifest_only = extract_metadata_claims_from_manifest(
        material.manifest,
        reader,
        reconciliation=reconciliation,
    )
    assert manifest_only == claims


def test_reconciliation_without_english_description_uses_acquisition_nvd() -> None:
    material, reader = _material_and_reader(
        _cna_record(description="Historical CNA description"),
        material_description="Historical CNA description",
        material_source="cna",
        nvd_record=_nvd_record(description="Acquisition NVD fallback"),
    )

    claims = extract_metadata_claims(
        material,
        reader,
        reconciliation=_reconciliation(_cna_record(description=None)),
    )

    assert claims.description == "Acquisition NVD fallback"
    assert claims.description_source == "nvd"
    assert claims.description_artifact_sha256 == _NVD_SHA


def test_extract_metadata_claims_falls_back_to_nvd_description() -> None:
    material, reader = _material_and_reader(
        _cna_record(description=None),
        material_description="NVD fallback",
        material_source="nvd",
        nvd_record=_nvd_record(description="NVD fallback"),
    )

    claims = extract_metadata_claims(material, reader)

    assert claims.description == "NVD fallback"
    assert claims.description_source == "nvd"
    assert claims.description_artifact_sha256 == _NVD_SHA


def test_extract_metadata_claims_unions_conflicting_cwe_sources() -> None:
    material, reader = _material_and_reader(
        _cna_record(
            problem_types=[
                {
                    "descriptions": [
                        {
                            "lang": "en",
                            "cweId": "CWE-79",
                            "description": "CWE-79: Improper Neutralization",
                        },
                        {
                            "lang": "en",
                            "description": "also classified as CWE-1000",
                        },
                    ]
                }
            ]
        ),
        material_description="CNA description",
        material_source="cna",
        nvd_record=_nvd_record(
            weaknesses=[
                {
                    "description": [
                        {"lang": "en", "value": "CWE-79"},
                        {"lang": "en", "value": "CWE-89"},
                        {"lang": "en", "value": "NVD-CWE-noinfo"},
                    ]
                }
            ]
        ),
    )

    claims = extract_metadata_claims(material, reader)

    assert claims.cwe_ids == ("CWE-79", "CWE-89", "CWE-1000")
    assert claims.cwe_claims == (
        CweClaim("CWE-79", "cna", _CNA_SHA),
        CweClaim("CWE-79", "nvd", _NVD_SHA),
        CweClaim("CWE-89", "nvd", _NVD_SHA),
        CweClaim("CWE-1000", "cna", _CNA_SHA),
    )
    assert claims.to_dict()["cwe_ids"] == ["CWE-79", "CWE-89", "CWE-1000"]


def test_extract_metadata_claims_allows_no_cwe() -> None:
    material, reader = _material_and_reader(
        _cna_record(problem_types=[]),
        material_description="CNA description",
        material_source="cna",
        nvd_record=_nvd_record(
            weaknesses=[
                {"description": [{"lang": "en", "value": "NVD-CWE-noinfo"}]}
            ]
        ),
    )

    claims = extract_metadata_claims(material, reader)

    assert claims.cwe_ids == ()
    assert claims.cwe_claims == ()


@pytest.mark.parametrize("bad_identity", ["cna", "nvd"])
def test_extract_metadata_claims_rejects_record_identity_mismatch(
    bad_identity: str,
) -> None:
    cna = _cna_record(cve_id="CVE-2026-99999" if bad_identity == "cna" else _CVE_ID)
    nvd = _nvd_record(cve_id="CVE-2026-99999" if bad_identity == "nvd" else _CVE_ID)
    material, reader = _material_and_reader(
        cna,
        material_description="CNA description",
        material_source="cna",
        nvd_record=nvd,
    )

    with pytest.raises(ValueError, match="identity mismatch"):
        extract_metadata_claims(material, reader)


@pytest.mark.parametrize(
    "description,source,error",
    [
        ("Fabricated description", "cna", "description mismatch"),
        ("CNA description", "nvd", "description source mismatch"),
    ],
)
def test_extract_metadata_claims_rejects_material_description_drift(
    description: str,
    source: str,
    error: str,
) -> None:
    material, reader = _material_and_reader(
        _cna_record(),
        material_description=description,
        material_source=source,
        nvd_record=_nvd_record(),
    )

    with pytest.raises(ValueError, match=error):
        extract_metadata_claims(material, reader)
