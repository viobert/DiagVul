"""Official metadata sources used by :mod:`cvedata_collect`."""

from diagvul.collection.sources.cvelist import (
    OFFICIAL_CVELIST_REPOSITORY,
    CVEListError,
    CVEListFormatError,
    CVEListSource,
)
from diagvul.collection.sources.github import (
    GITHUB_API_ROOT,
    GITHUB_API_VERSION,
    GITHUB_PUBLIC_MIN_INTERVAL_SECONDS,
    GITHUB_SHA_MEDIA_TYPE,
    GithubResolutionError,
    GitHubApiResponse,
    GitHubCommitClient,
    GitHubCommitResolution,
)
from diagvul.collection.sources.nvd import (
    NVD_ATTRIBUTION_NOTICE,
    NVD_CVE_API_URL,
    NVDClient,
    NVDResponseError,
)

__all__ = [
    "CVEListError",
    "CVEListFormatError",
    "CVEListSource",
    "GITHUB_API_ROOT",
    "GITHUB_API_VERSION",
    "GITHUB_PUBLIC_MIN_INTERVAL_SECONDS",
    "GITHUB_SHA_MEDIA_TYPE",
    "GithubResolutionError",
    "GitHubApiResponse",
    "GitHubCommitClient",
    "GitHubCommitResolution",
    "NVDClient",
    "NVDResponseError",
    "NVD_ATTRIBUTION_NOTICE",
    "NVD_CVE_API_URL",
    "OFFICIAL_CVELIST_REPOSITORY",
]
