from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from string import Template
from typing import Any, Mapping

import yaml

from diagvul.common.resources import resource_path

from diagvul.collection.http import RetryPolicy


CONFIG_SCHEMA_VERSION = "cvedata_collect.config.v1"
DEFAULT_START = datetime(2025, 1, 1, tzinfo=timezone.utc)
DEFAULT_END = datetime(2026, 6, 1, tzinfo=timezone.utc)
DEFAULT_TARGET_SAMPLES = 20
DEFAULT_MAX_CANDIDATES = 2_000
MAX_CANDIDATES_LIMIT = 100_000
NVD_NO_KEY_MIN_INTERVAL_SECONDS = 6.5
NVD_KEY_MIN_INTERVAL_SECONDS = 0.6
NVD_RATE_LIMIT_RETRY_FLOOR_SECONDS = 30.0
DEFAULT_CVELIST_REPO_URL = "https://github.com/CVEProject/cvelistV5.git"
DEFAULT_CVELIST_REF = "main"
DEFAULT_NVD_ENDPOINT = "https://services.nvd.nist.gov/rest/json/cves/2.0"
DEFAULT_NVD_API_KEY_ENV = "NVD_API_KEY"
DEFAULT_USER_AGENT = "DiagVul-CVEDataCollect/0.1 (academic research)"
SUPPORTED_SUFFIXES = frozenset(
    {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"}
)


def _utc_iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _as_mapping(value: Any, field: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"`{field}` must be a YAML mapping.")
    return value


def _reject_unknown(raw: Mapping[str, Any], allowed: set[str], field: str) -> None:
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"Unknown keys in `{field}`: {unknown}")


def _positive_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"`{field}` must be a positive number.")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"`{field}` must be > 0, got {value!r}.")
    return result


def _positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"`{field}` must be a positive integer, got {value!r}.")
    return value


def _required_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"`{field}` must be a non-empty string.")
    return value.strip()


def _parse_utc_datetime(value: Any, field: str) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, date):
        parsed = datetime.combine(value, time.min, tzinfo=timezone.utc)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"`{field}` must not be empty.")
        if len(text) == 10:
            try:
                parsed = datetime.combine(date.fromisoformat(text), time.min, tzinfo=timezone.utc)
            except ValueError as exc:
                raise ValueError(f"`{field}` is not an ISO date: {value!r}.") from exc
        else:
            if text.endswith("Z"):
                text = f"{text[:-1]}+00:00"
            try:
                parsed = datetime.fromisoformat(text)
            except ValueError as exc:
                raise ValueError(f"`{field}` is not an ISO datetime: {value!r}.") from exc
    else:
        raise ValueError(f"`{field}` must be an ISO date or datetime.")
    if parsed.tzinfo is None:
        raise ValueError(f"`{field}` datetime must include a timezone.")
    return parsed.astimezone(timezone.utc)


def _expand_path(value: Any, field: str, env: Mapping[str, str]) -> Path:
    text = _required_string(value, field)
    try:
        expanded = Template(text).substitute(env)
    except KeyError as exc:
        raise ValueError(
            f"Unresolved environment variable in `{field}`: {exc.args[0]}"
        ) from exc
    path = Path(os.path.expanduser(expanded))
    if not path.is_absolute():
        raise ValueError(f"`{field}` must resolve to an absolute path: {path}")
    return path


@dataclass(frozen=True, slots=True)
class DateRange:
    start: datetime = DEFAULT_START
    end: datetime = DEFAULT_END

    def validate(self) -> None:
        if self.start.tzinfo is None or self.end.tzinfo is None:
            raise ValueError("Collection date range must be timezone-aware.")
        if self.start >= self.end:
            raise ValueError(
                f"Collection range must be non-empty and half-open: "
                f"[{_utc_iso(self.start)}, {_utc_iso(self.end)})."
            )

    def contains(self, value: datetime) -> bool:
        if value.tzinfo is None:
            raise ValueError("Published datetime must be timezone-aware.")
        candidate = value.astimezone(timezone.utc)
        return self.start <= candidate < self.end

    def to_dict(self) -> dict[str, str]:
        return {"start": _utc_iso(self.start), "end": _utc_iso(self.end)}


@dataclass(frozen=True, slots=True)
class HttpConfig:
    user_agent: str = DEFAULT_USER_AGENT
    timeout_seconds: float = 60.0
    max_attempts: int = 4
    backoff_initial_seconds: float = 2.0
    backoff_max_seconds: float = 60.0

    def validate(self) -> None:
        _required_string(self.user_agent, "http.user_agent")
        timeout = _positive_number(self.timeout_seconds, "http.timeout_seconds")
        if not 1 <= timeout <= 600:
            raise ValueError("`http.timeout_seconds` must be between 1 and 600.")
        _positive_int(self.max_attempts, "http.max_attempts")
        _positive_number(self.backoff_initial_seconds, "http.backoff_initial_seconds")
        _positive_number(self.backoff_max_seconds, "http.backoff_max_seconds")
        if self.backoff_initial_seconds > self.backoff_max_seconds:
            raise ValueError("HTTP initial backoff cannot exceed maximum backoff.")

    def retry_policy(self) -> RetryPolicy:
        """Return the complete runtime policy represented by this config."""

        self.validate()
        return RetryPolicy.from_max_attempts(
            self.max_attempts,
            initial_backoff_seconds=self.backoff_initial_seconds,
            max_backoff_seconds=self.backoff_max_seconds,
            rate_limit_floor_seconds=NVD_RATE_LIMIT_RETRY_FLOOR_SECONDS,
        )


@dataclass(frozen=True, slots=True)
class CveListConfig:
    repo_url: str = DEFAULT_CVELIST_REPO_URL
    ref: str = DEFAULT_CVELIST_REF

    def validate(self) -> None:
        _required_string(self.repo_url, "cvelist.repo_url")
        _required_string(self.ref, "cvelist.ref")
        if not self.repo_url.startswith("https://"):
            raise ValueError("`cvelist.repo_url` must use HTTPS.")
        if self.repo_url != DEFAULT_CVELIST_REPO_URL:
            raise ValueError(
                "The initial collector accepts only the official CVE List V5 "
                f"repository: {DEFAULT_CVELIST_REPO_URL}"
            )
        if self.ref != DEFAULT_CVELIST_REF:
            raise ValueError(
                "The initial collector accepts only the official CVE List V5 "
                f"`{DEFAULT_CVELIST_REF}` branch."
            )


@dataclass(frozen=True, slots=True)
class NvdConfig:
    enabled: bool = True
    endpoint: str = DEFAULT_NVD_ENDPOINT
    api_key_env: str = DEFAULT_NVD_API_KEY_ENV
    request_interval_seconds: float = NVD_NO_KEY_MIN_INTERVAL_SECONDS

    def validate(self, env: Mapping[str, str]) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("`nvd.enabled` must be a boolean.")
        if not self.enabled:
            return
        _required_string(self.endpoint, "nvd.endpoint")
        _required_string(self.api_key_env, "nvd.api_key_env")
        if not self.endpoint.startswith("https://"):
            raise ValueError("`nvd.endpoint` must use HTTPS.")
        if self.endpoint != DEFAULT_NVD_ENDPOINT:
            raise ValueError(
                "The initial collector accepts only the official NVD CVE API "
                f"endpoint: {DEFAULT_NVD_ENDPOINT}"
            )
        interval = _positive_number(
            self.request_interval_seconds, "nvd.request_interval_seconds"
        )
        has_key = bool(env.get(self.api_key_env, "").strip())
        minimum = NVD_KEY_MIN_INTERVAL_SECONDS if has_key else NVD_NO_KEY_MIN_INTERVAL_SECONDS
        if interval < minimum:
            mode = "with an API key" if has_key else "without an API key"
            raise ValueError(
                f"NVD request interval {interval:g}s is unsafe {mode}; "
                f"minimum is {minimum:g}s."
            )
