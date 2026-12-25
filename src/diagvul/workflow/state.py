from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class WorkflowState:
    built_sources: list[str] = field(default_factory=list)
    merged: bool = False
