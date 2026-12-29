from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Iterable

from .catalog import tokenize


class Bm25Index:
    def __init__(self, payload: dict) -> None:
        self.ids = [str(item) for item in payload["ids"]]
        self.documents = [[str(token) for token in item] for item in payload["documents"]]
        self.idf = {str(term): float(value) for term, value in payload["idf"].items()}
        self.average_document_length = float(payload["average_document_length"])
        self.k1 = float(payload["k1"])
        self.b = float(payload["b"])

    def search(self, query: str, *, top_k: int) -> list[tuple[str, float]]:
        query_terms = list(dict.fromkeys(tokenize(query)))
        scores: list[tuple[str, float]] = []
        for cwe_id, document in zip(self.ids, self.documents, strict=True):
            frequencies = Counter(document)
            length_normalization = 1 - self.b + self.b * (
                len(document) / self.average_document_length
            )
            score = 0.0
            for term in query_terms:
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                numerator = frequency * (self.k1 + 1)
                denominator = frequency + self.k1 * length_normalization
                score += self.idf.get(term, 0.0) * numerator / denominator
            if score > 0.0:
                scores.append((cwe_id, score))
        scores.sort(key=lambda item: (-item[1], item[0]))
        return scores[:top_k]


def reciprocal_rank_fusion(
    rankings: Iterable[list[tuple[str, float]]], *, rrf_k: int = 60
) -> list[tuple[str, float]]:
    if rrf_k < 1:
        raise ValueError(f"rrf_k must be >= 1, got {rrf_k}")
    scores: defaultdict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, (cwe_id, _) in enumerate(ranking, start=1):
            scores[cwe_id] += 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def expand_graph(
    ranking: list[tuple[str, float]],
    *,
    graph: dict[str, dict[str, list[str]]],
    usable_ids: set[str],
    source_k: int,
    directions: tuple[str, ...] = ("parents", "children"),
    hops: int = 1,
    decay: float = 0.9,
) -> tuple[list[tuple[str, float]], dict[str, list[str]]]:
    if not directions or any(item not in {"parents", "children"} for item in directions):
        raise ValueError(f"Unsupported graph directions: {directions!r}")
    if hops < 1:
        raise ValueError(f"hops must be >= 1, got {hops}")
    if not 0.0 < decay <= 1.0:
        raise ValueError(f"decay must be in (0, 1], got {decay}")
    scores = dict(ranking)
    graph_sources: defaultdict[str, list[str]] = defaultdict(list)
    for source_id, source_score in ranking[:source_k]:
        frontier = {source_id}
        visited = {source_id}
        for hop in range(1, hops + 1):
            next_frontier: set[str] = set()
            for current_id in sorted(frontier):
                edges = graph.get(current_id) or {}
                for direction in directions:
                    for neighbor_id in edges.get(direction) or []:
                        if neighbor_id in visited:
                            continue
                        visited.add(neighbor_id)
                        next_frontier.add(neighbor_id)
                        if neighbor_id not in usable_ids:
                            continue
                        graph_sources[neighbor_id].append(source_id)
                        scores[neighbor_id] = max(
                            scores.get(neighbor_id, -math.inf),
                            source_score * (decay**hop),
                        )
            frontier = next_frontier
            if not frontier:
                break
    expanded = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return expanded, dict(graph_sources)
