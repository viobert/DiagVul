"""Configuration for network-only, full-range evidence acquisition."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

from diagvul.common.resources import resource_path

from .config import (
    CveListConfig,
    DateRange,
    HttpConfig,
    NvdConfig,
    SUPPORTED_SUFFIXES,
    _as_mapping,
    _expand_path,
    _parse_utc_datetime,
    _positive_int,
    _positive_number,
    _reject_unknown,
    _required_string,
)
from .sources.github import GITHUB_PUBLIC_MIN_INTERVAL_SECONDS


ACQUIRE_CONFIG_SCHEMA_VERSION = "cvedata_collect.acquire.config.v1"
DEFAULT_ACQUIRE_CONFIG_PATH = resource_path("configs/cvedata_collect/acquire.example.yaml")


@dataclass(frozen=True, slots=True)
class GitAcquireConfig:
    """Bounded and deliberately conservative Git transport policy."""

    request_interval_seconds: float = 1.5
    batch_size: int = 16
    max_attempts: int = 3
    backoff_initial_seconds: float = 30.0
    backoff_max_seconds: float = 300.0
    max_blob_bytes: int = 32 * 1024 * 1024
    max_patch_bytes: int = 128 * 1024 * 1024
    max_cpp_files_per_commit: int = 512
    github_api_token_env: str = "GITHUB_TOKEN"
    github_api_request_interval_seconds: float = 61.0

    def validate(self) -> None:
        interval = _positive_number(
            self.request_interval_seconds, "git.request_interval_seconds"
        )
        if interval < 1.0:
            raise ValueError(
                "`git.request_interval_seconds` must be >= 1 second for the "
                "single-process public-repository acquisition policy."
            )
        batch_size = _positive_int(self.batch_size, "git.batch_size")
        if batch_size > 64:
            raise ValueError("`git.batch_size` must be <= 64.")
        max_attempts = _positive_int(self.max_attempts, "git.max_attempts")
        if max_attempts > 5:
            raise ValueError("`git.max_attempts` must be <= 5.")
        initial = _positive_number(
            self.backoff_initial_seconds, "git.backoff_initial_seconds"
        )
        maximum = _positive_number(
            self.backoff_max_seconds, "git.backoff_max_seconds"
        )
        if initial > maximum:
            raise ValueError("Git initial backoff cannot exceed maximum backoff.")
        for field, value in (
            ("git.max_blob_bytes", self.max_blob_bytes),
            ("git.max_patch_bytes", self.max_patch_bytes),
            ("git.max_cpp_files_per_commit", self.max_cpp_files_per_commit),
        ):
            _positive_int(value, field)
        if self.max_patch_bytes < self.max_blob_bytes:
            raise ValueError("`git.max_patch_bytes` must be >= `git.max_blob_bytes`.")
        _required_string(self.github_api_token_env, "git.github_api_token_env")
        github_interval = _positive_number(
            self.github_api_request_interval_seconds,
            "git.github_api_request_interval_seconds",
        )
        if github_interval < GITHUB_PUBLIC_MIN_INTERVAL_SECONDS:
            raise ValueError(
                "`git.github_api_request_interval_seconds` must be >= "
                f"{GITHUB_PUBLIC_MIN_INTERVAL_SECONDS:g} seconds."
            )

    def execution_dict(self) -> dict[str, Any]:
        return asdict(self)

    def contract_dict(self) -> dict[str, int]:
        return {
            "max_blob_bytes": self.max_blob_bytes,
            "max_patch_bytes": self.max_patch_bytes,
            "max_cpp_files_per_commit": self.max_cpp_files_per_commit,
        }


@dataclass(frozen=True, slots=True)
class AcquireConfig:
    """Immutable acquisition contract plus replaceable execution policy."""

    data_root: Path
    date_range: DateRange = DateRange()
    allowed_suffixes: tuple[str, ...] = tuple(sorted(SUPPORTED_SUFFIXES))
    cvelist: CveListConfig = CveListConfig()
    nvd: NvdConfig = NvdConfig()
    http: HttpConfig = HttpConfig()
    git: GitAcquireConfig = GitAcquireConfig()
    schema_version: str = ACQUIRE_CONFIG_SCHEMA_VERSION

    def validate(self, env: Mapping[str, str] | None = None) -> None:
        environment = os.environ if env is None else env
        if self.schema_version != ACQUIRE_CONFIG_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported acquisition config `{self.schema_version}`; "
                f"expected `{ACQUIRE_CONFIG_SCHEMA_VERSION}`."
            )
        if not self.data_root.is_absolute():
            raise ValueError(f"`data_root` must be absolute: {self.data_root}")
        self.date_range.validate()
        if not self.allowed_suffixes:
            raise ValueError("`allowed_suffixes` must not be empty.")
        invalid = sorted(set(self.allowed_suffixes) - SUPPORTED_SUFFIXES)
        if invalid:
            raise ValueError(f"Non-C/C++ suffixes are not allowed: {invalid}")
        if len(set(self.allowed_suffixes)) != len(self.allowed_suffixes):
            raise ValueError("`allowed_suffixes` contains duplicates.")
        self.cvelist.validate()
        self.nvd.validate(environment)
        self.http.validate()
        self.git.validate()
        github_token_present = bool(
            environment.get(self.git.github_api_token_env, "").strip()
        )
        github_minimum = (
            GITHUB_PUBLIC_MIN_INTERVAL_SECONDS
            if github_token_present
            else 61.0
        )
        if self.git.github_api_request_interval_seconds < github_minimum:
            mode = "with a GitHub token" if github_token_present else "without a GitHub token"
            raise ValueError(
                "GitHub API request interval "
                f"{self.git.github_api_request_interval_seconds:g}s is unsafe "
                f"{mode}; minimum is {github_minimum:g}s."
            )

    def nvd_api_key(self, env: Mapping[str, str] | None = None) -> str | None:
        environment = os.environ if env is None else env
        value = environment.get(self.nvd.api_key_env, "").strip()
        return value or None

    def github_api_token(self, env: Mapping[str, str] | None = None) -> str | None:
        environment = os.environ if env is None else env
        value = environment.get(self.git.github_api_token_env, "").strip()
        return value or None

    def contract_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "date_range": self.date_range.to_dict(),
            "allowed_suffixes": list(self.allowed_suffixes),
            "cvelist": asdict(self.cvelist),
            "nvd": {
                "enabled": self.nvd.enabled,
                "endpoint": self.nvd.endpoint,
            },
            "git": self.git.contract_dict(),
            "providers": ["github", "gitlab", "kernel"],
        }

    def execution_dict(self) -> dict[str, Any]:
        return {
            "data_root": str(self.data_root),
            "nvd": {
                **asdict(self.nvd),
                "api_key_present": self.nvd_api_key() is not None,
            },
            "http": asdict(self.http),
            "git": self.git.execution_dict(),
            "github_api_token_present": self.github_api_token() is not None,
        }

    def contract_fingerprint(self) -> str:
        payload = json.dumps(
            self.contract_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def load_acquire_config(
    path: str | Path | None = None,
    *,
    overrides: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> AcquireConfig:
    """Load a strict acquisition config without legacy target/sample fields."""

    import yaml

    environment = os.environ if env is None else env
    config_path = DEFAULT_ACQUIRE_CONFIG_PATH if path is None else Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Acquisition config not found: {config_path}")
    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    raw = dict(_as_mapping(loaded, "config"))
    raw.update(dict(overrides or {}))
    _reject_unknown(
        raw,
        {
            "schema_version",
            "data_root",
            "date_range",
            "allowed_suffixes",
            "cvelist",
            "nvd",
            "http",
            "git",
        },
        "config",
    )

    dates = _as_mapping(raw.get("date_range"), "date_range")
    _reject_unknown(dates, {"start", "end"}, "date_range")
    cvelist_raw = _as_mapping(raw.get("cvelist"), "cvelist")
    _reject_unknown(cvelist_raw, {"repo_url", "ref"}, "cvelist")
    nvd_raw = _as_mapping(raw.get("nvd"), "nvd")
    _reject_unknown(
        nvd_raw,
        {"enabled", "endpoint", "api_key_env", "request_interval_seconds"},
        "nvd",
    )
    http_raw = _as_mapping(raw.get("http"), "http")
    _reject_unknown(
        http_raw,
        {
            "user_agent",
            "timeout_seconds",
            "max_attempts",
            "backoff_initial_seconds",
            "backoff_max_seconds",
        },
        "http",
    )
    git_raw = _as_mapping(raw.get("git"), "git")
    _reject_unknown(
        git_raw,
        {
            "request_interval_seconds",
            "batch_size",
            "max_attempts",
            "backoff_initial_seconds",
            "backoff_max_seconds",
            "max_blob_bytes",
            "max_patch_bytes",
            "max_cpp_files_per_commit",
            "github_api_token_env",
            "github_api_request_interval_seconds",
        },
        "git",
    )

    suffixes_raw = raw.get("allowed_suffixes", tuple(sorted(SUPPORTED_SUFFIXES)))
    if not isinstance(suffixes_raw, (list, tuple)):
        raise ValueError("`allowed_suffixes` must be a YAML sequence.")
    suffixes = tuple(
        _required_string(item, "allowed_suffixes[]").lower()
        for item in suffixes_raw
    )
    if any(not suffix.startswith(".") for suffix in suffixes):
        raise ValueError("Every C/C++ suffix must start with `.`.")

    config = AcquireConfig(
        schema_version=str(
            raw.get("schema_version", ACQUIRE_CONFIG_SCHEMA_VERSION)
        ),
        data_root=_expand_path(
            raw.get("data_root", "${CVEDATA_COLLECT_DATA_ROOT}"),
            "data_root",
            environment,
        ),
        date_range=DateRange(
            start=_parse_utc_datetime(
                dates.get("start", "2025-01-01"), "date_range.start"
            ),
            end=_parse_utc_datetime(
                dates.get("end", "2026-06-01"), "date_range.end"
            ),
        ),
        allowed_suffixes=suffixes,
        cvelist=CveListConfig(
            repo_url=_required_string(
                cvelist_raw.get(
                    "repo_url", "https://github.com/CVEProject/cvelistV5.git"
                ),
                "cvelist.repo_url",
            ),
            ref=_required_string(cvelist_raw.get("ref", "main"), "cvelist.ref"),
        ),
        nvd=NvdConfig(
            enabled=nvd_raw.get("enabled", True),
            endpoint=_required_string(
                nvd_raw.get(
                    "endpoint", "https://services.nvd.nist.gov/rest/json/cves/2.0"
                ),
                "nvd.endpoint",
            ),
            api_key_env=_required_string(
                nvd_raw.get("api_key_env", "NVD_API_KEY"), "nvd.api_key_env"
            ),
            request_interval_seconds=_positive_number(
                nvd_raw.get("request_interval_seconds", 6.5),
                "nvd.request_interval_seconds",
            ),
        ),
        http=HttpConfig(
            user_agent=_required_string(
                http_raw.get(
                    "user_agent", "DiagVul-CVEDataCollect/0.2 (academic research)"
                ),
                "http.user_agent",
            ),
            timeout_seconds=_positive_number(
                http_raw.get("timeout_seconds", 120), "http.timeout_seconds"
            ),
            max_attempts=_positive_int(
                http_raw.get("max_attempts", 4), "http.max_attempts"
            ),
            backoff_initial_seconds=_positive_number(
                http_raw.get("backoff_initial_seconds", 2),
                "http.backoff_initial_seconds",
            ),
            backoff_max_seconds=_positive_number(
                http_raw.get("backoff_max_seconds", 60),
                "http.backoff_max_seconds",
            ),
        ),
        git=GitAcquireConfig(
            request_interval_seconds=_positive_number(
                git_raw.get("request_interval_seconds", 1.5),
                "git.request_interval_seconds",
            ),
            batch_size=_positive_int(git_raw.get("batch_size", 16), "git.batch_size"),
            max_attempts=_positive_int(
                git_raw.get("max_attempts", 3), "git.max_attempts"
            ),
            backoff_initial_seconds=_positive_number(
                git_raw.get("backoff_initial_seconds", 30),
                "git.backoff_initial_seconds",
            ),
            backoff_max_seconds=_positive_number(
                git_raw.get("backoff_max_seconds", 300),
                "git.backoff_max_seconds",
            ),
            max_blob_bytes=_positive_int(
                git_raw.get("max_blob_bytes", 32 * 1024 * 1024),
                "git.max_blob_bytes",
            ),
            max_patch_bytes=_positive_int(
                git_raw.get("max_patch_bytes", 128 * 1024 * 1024),
                "git.max_patch_bytes",
            ),
            max_cpp_files_per_commit=_positive_int(
                git_raw.get("max_cpp_files_per_commit", 512),
                "git.max_cpp_files_per_commit",
            ),
            github_api_token_env=_required_string(
                git_raw.get("github_api_token_env", "GITHUB_TOKEN"),
                "git.github_api_token_env",
            ),
            github_api_request_interval_seconds=_positive_number(
                git_raw.get("github_api_request_interval_seconds", 61.0),
                "git.github_api_request_interval_seconds",
            ),
        ),
    )
    config.validate(environment)
    return config
