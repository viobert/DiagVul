"""Conservative client for NVD's official CVE API 2.0."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable

from diagvul.collection.http import JsonHttpClient, RetryPolicy, SerialRequestGate


NVD_CVE_API_URL = "https://services.nvd.nist.gov/rest/json/cves/2.0"
NVD_ATTRIBUTION_NOTICE = (
    "This product uses data from the NVD API but is not endorsed or certified "
    "by the NVD."
)
_CVE_ID_PATTERN = re.compile(r"^CVE-\d{4}-\d{4,}$")
NVD_PROCESS_MIN_INTERVAL_SECONDS = 6.5

# Every client has a gate for its configured interval and nests it inside this
# process-wide gate. Separate instances therefore cannot bypass the conservative
# public floor or issue requests concurrently.
_NVD_REQUEST_GATE = SerialRequestGate(
    min_interval_seconds=NVD_PROCESS_MIN_INTERVAL_SECONDS
)


class NVDResponseError(RuntimeError):
    """Raised when a successful NVD response has an unexpected structure."""


class NVDClient:
    """Fetch raw NVD CVE objects in batches of at most 100 identifiers.

    Responses are cached on disk before being mapped by identifier. Cache hits
    perform no network request and therefore consume no NVD rate-limit budget.
    """

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        api_key: str | None = None,
        user_agent: str = "DiagVul-cvedata_collect/0.1 (academic research)",
        timeout_seconds: float = 60.0,
        request_interval_seconds: float = NVD_PROCESS_MIN_INTERVAL_SECONDS,
        retry_policy: RetryPolicy | None = None,
        max_retries: int | None = None,
    ) -> None:
        if api_key is not None and not api_key.strip():
            raise ValueError("api_key must be non-empty when provided")
        if retry_policy is not None and max_retries is not None:
            raise ValueError("Pass retry_policy or max_retries, not both")
        client_gate = SerialRequestGate(
            min_interval_seconds=request_interval_seconds,
            shared_gate=_NVD_REQUEST_GATE,
        )
        if client_gate.min_interval_seconds <= 0:
            raise ValueError("request_interval_seconds must be positive")
        effective_retry_policy = retry_policy
        if effective_retry_policy is None:
            effective_retry_policy = RetryPolicy(
                max_retries=3 if max_retries is None else max_retries
            )
        self.api_key = api_key.strip() if api_key is not None else None
        self.last_response: dict[str, Any] | None = None
        self._http = JsonHttpClient(
            cache_dir=cache_dir,
            user_agent=user_agent,
            timeout_seconds=timeout_seconds,
            retry_policy=effective_retry_policy,
            request_gate=client_gate,
        )

    def fetch_by_ids(
        self,
        cve_ids: Iterable[str],
        *,
        refresh: bool = False,
    ) -> dict[str, dict[str, Any] | None]:
        """Return raw NVD ``cve`` objects keyed by requested CVE ID.

        The current API's ``cveIds`` parameter accepts no more than 100 IDs.
        Missing IDs are retained in the result with ``None`` so a caller can
        distinguish "not yet present in NVD" from an accidentally dropped row.
        """

        requested = _validate_and_deduplicate_ids(cve_ids)
        if not requested:
            return {}
        if len(requested) > 100:
            raise ValueError(
                f"NVD cveIds accepts at most 100 IDs per request; got {len(requested)}"
            )

        query_ids = sorted(requested)
        headers = {"apiKey": self.api_key} if self.api_key is not None else None
        response = self._http.get_json(
            NVD_CVE_API_URL,
            params={"cveIds": ",".join(query_ids)},
            cache_key=f"nvd-cves-v2-{'-'.join(query_ids)}",
            headers=headers,
            refresh=refresh,
        )
        if not isinstance(response, dict):
            raise NVDResponseError("NVD response must be a JSON object")
        self.last_response = response
        indexed = _index_response(response, set(requested))
        return {cve_id: indexed.get(cve_id) for cve_id in requested}

    @property
    def last_request_info(self) -> dict[str, Any] | None:
        value = self._http.last_request_info
        return None if value is None else dict(value)

    @property
    def effective_request_interval_seconds(self) -> float:
        gate = self._http.request_gate
        return 0.0 if gate is None else gate.effective_min_interval_seconds


def _validate_and_deduplicate_ids(cve_ids: Iterable[str]) -> list[str]:
    if isinstance(cve_ids, (str, bytes)):
        raise TypeError("cve_ids must be an iterable of CVE ID strings, not a string")
    result: list[str] = []
    seen: set[str] = set()
    for cve_id in cve_ids:
        if not isinstance(cve_id, str) or not _CVE_ID_PATTERN.fullmatch(cve_id):
            raise ValueError(f"Invalid canonical CVE ID: {cve_id!r}")
        if cve_id not in seen:
            seen.add(cve_id)
            result.append(cve_id)
    return result


def _index_response(
    response: object,
    requested_ids: set[str],
) -> dict[str, dict[str, Any]]:
    if not isinstance(response, dict):
        raise NVDResponseError("NVD response must be a JSON object")
    vulnerabilities = response.get("vulnerabilities")
    if not isinstance(vulnerabilities, list):
        raise NVDResponseError("NVD response.vulnerabilities must be a list")

    indexed: dict[str, dict[str, Any]] = {}
    for index, wrapper in enumerate(vulnerabilities):
        if not isinstance(wrapper, dict):
            raise NVDResponseError(
                f"NVD vulnerabilities[{index}] must be an object"
            )
        cve = wrapper.get("cve")
        if not isinstance(cve, dict):
            raise NVDResponseError(
                f"NVD vulnerabilities[{index}].cve must be an object"
            )
        cve_id = cve.get("id")
        if not isinstance(cve_id, str) or not _CVE_ID_PATTERN.fullmatch(cve_id):
            raise NVDResponseError(
                f"NVD vulnerabilities[{index}].cve.id is invalid: {cve_id!r}"
            )
        if cve_id not in requested_ids:
            raise NVDResponseError(f"NVD returned unrequested CVE ID: {cve_id}")
        if cve_id in indexed:
            raise NVDResponseError(f"NVD returned duplicate CVE ID: {cve_id}")
        indexed[cve_id] = cve
    return indexed
