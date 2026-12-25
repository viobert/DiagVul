from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from diagvul.modeling.infer.pipeline import ArtifactAdapter
from diagvul.modeling.infer.recovery import RecoveryPolicy
from diagvul.modeling.infer.strategies import PreparedStrategy


class LiveMetricsProvider(Protocol):
    """Minimal progress-metric surface consumed by the ordered writer.

    Providers own metric semantics and input fields.  The writer only forwards
    an adapter-produced metric record and renders the provider's named snapshot.
    """

    @property
    def display(self) -> tuple[str, ...]:
        ...

    def add(self, record: Mapping[str, Any]) -> None:
        ...

    def snapshot(self) -> dict[str, float | None]:
        ...


@dataclass(frozen=True, slots=True)
class MetadataBuildContext:
    config: Any
    dataset: Any
    prompts: Any
    effective_chat_protocol: Mapping[str, Any]
    model_manifest: dict[str, Any]
    server_environment: Any | None
    client_environment: Any | None
    server_tokenization_canary: dict[str, Any] | None
    preflight: dict[str, Any]
    selected_indices: tuple[int, ...]
    preflight_only: bool


@dataclass(frozen=True, slots=True)
class DatasetArtifactContext:
    dataset: Any
    config: Any
    selected_indices: tuple[int, ...]
    prompts: Any
    prompt_token_counts: Mapping[int, int]
    effective_chat_protocol_sha256: str
    official_chat_template_sha256: str | None
    model_manifest_canonical_sha256: str
    server_environment: Any
    client_environment: Any
    server_tokenization_canary_sha256: str
    allowed_environment_bindings: frozenset[tuple[str, str, str, str]] | None = None


class ExperimentRuntimeBinding(Protocol):
    """Experiment-specific edge around the generic online execution loop.

    A binding freezes a prepared inference strategy together with one artifact
    contract.  Producer queues, HTTP transport, concurrency and ordered writing
    remain independent of task-specific result schemas.
    """

    @property
    def prepared_strategy(self) -> PreparedStrategy:
        ...

    @property
    def artifact_adapter(self) -> ArtifactAdapter:
        ...

    @property
    def recovery_policy(self) -> RecoveryPolicy:
        ...

    @property
    def successful_terminal_statuses(self) -> frozenset[str]:
        ...

    def build_metadata(self, context: MetadataBuildContext) -> dict[str, Any]:
        ...

    def validate_resume_prefix(
        self,
        existing_rows: tuple[dict[str, Any], ...],
        context: DatasetArtifactContext,
    ) -> set[tuple[str, type[Any], str | int]]:
        ...

    def selected_rows(
        self,
        context: DatasetArtifactContext,
        *,
        existing_keys: set[tuple[str, type[Any], str | int]],
    ) -> Iterable[dict[str, Any]]:
        ...

    def create_live_metrics(self, project_root: Path) -> LiveMetricsProvider:
        ...
