from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class CweDocument:
    cwe_id: str
    name: str
    lexical_text: str
    semantic_text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CweQuery:
    sample_id: str
    issue_id: str
    lexical_query: str
    semantic_query: str
    gold_cwe_ids: tuple[str, ...]

    @property
    def query_id(self) -> str:
        return f"{self.sample_id}:{self.issue_id}"

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["query_id"] = self.query_id
        payload["gold_cwe_ids"] = list(self.gold_cwe_ids)
        return payload


@dataclass
class RetrievalCandidate:
    cwe_id: str
    name: str
    semantic_text: str
    scores: dict[str, float] = field(default_factory=dict)
    ranks: dict[str, int] = field(default_factory=dict)
    graph_sources: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cwe_id": self.cwe_id,
            "name": self.name,
            "semantic_text": self.semantic_text,
            "scores": dict(sorted(self.scores.items())),
            "ranks": dict(sorted(self.ranks.items())),
            "graph_sources": sorted(set(self.graph_sources)),
        }
