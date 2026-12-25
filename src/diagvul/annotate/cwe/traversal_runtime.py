from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any

from diagvul.annotate.config import TraversalCweConfig
from diagvul.annotate.schema import ToolCallTrace


ACTIVE_ROOTS = (
    "CWE-284",
    "CWE-435",
    "CWE-664",
    "CWE-682",
    "CWE-691",
    "CWE-693",
    "CWE-697",
    "CWE-703",
    "CWE-707",
    "CWE-710",
)

CWE_ID_RE = re.compile(r"^CWE-\d+$")
NULL_CWE_VALUES = {"", "null", "none", "n/a", "na", "not_applicable", "not-selected"}


def _normalize_cwe_candidate(value: Any) -> str | None:
    if value is None:
        return None
    candidate = str(value).strip()
    if candidate.lower() in NULL_CWE_VALUES:
        return None
    if not CWE_ID_RE.fullmatch(candidate):
        return None
    return candidate


def _coerce_cwe_id_list(value: Any) -> list[str]:
    if isinstance(value, str):
        raw_items = re.split(r"[\s,]+", value.strip())
    elif isinstance(value, (list, tuple, set)):
        raw_items = list(value)
    else:
        raw_items = [value]
    cwe_ids: list[str] = []
    seen: set[str] = set()
    for raw_item in raw_items:
        cwe_id = _normalize_cwe_candidate(raw_item)
        if cwe_id and cwe_id not in seen:
            cwe_ids.append(cwe_id)
            seen.add(cwe_id)
    return cwe_ids


def _cwe_sort_key(cwe_id: str) -> int:
    try:
        return int(cwe_id.split("-", 1)[1])
    except (IndexError, ValueError):
        return 10**9


@dataclass(frozen=True)
class CweNode:
    cwe_id: str
    name: str
    description: str
    abstraction: str
    parents: tuple[str, ...]
    children: tuple[str, ...]

    @property
    def deprecated(self) -> bool:
        return self.name.upper().startswith("DEPRECATED:")


@dataclass
class CweToolState:
    tool_calls: int = 0
    invalid_tool_calls: int = 0
    backtracks: int = 0
    path: list[str] = field(default_factory=list)
    current_frontier: set[str] = field(default_factory=set)
    visible_nodes: set[str] = field(default_factory=set)
    preview_paths: dict[str, list[str]] = field(default_factory=dict)
    auto_path_validation: dict[str, Any] = field(default_factory=dict)
    traces: list[ToolCallTrace] = field(default_factory=list)


class CweGraph:
    def __init__(self, *, nodes: dict[str, CweNode], version: str, view_id: str) -> None:
        self.nodes = nodes
        self.version = version
        self.view_id = view_id

    @classmethod
    def load(
        cls,
        artifacts_dir: Path,
        *,
        view_id: str = "1000",
        expected_version: str | None = None,
    ) -> CweGraph:
        cards_path = artifacts_dir / f"cwe_model_cards_view_{view_id}.json"
        if not cards_path.exists():
            raise FileNotFoundError(f"CWE model cards not found: {cards_path}")
        raw = json.loads(cards_path.read_text(encoding="utf-8"))
        artifact_version = str(raw.get("version") or "").strip()
        artifact_view_id = str(raw.get("view_id") or "").strip()
        if expected_version is not None and artifact_version != expected_version:
            raise ValueError(
                f"CWE model-card version mismatch: expected {expected_version}, "
                f"got {artifact_version or '<missing>'} in {cards_path}."
            )
        if artifact_view_id != view_id:
            raise ValueError(
                f"CWE model-card view mismatch: expected {view_id}, "
                f"got {artifact_view_id or '<missing>'} in {cards_path}."
            )
        cards = raw.get("cards")
        if not isinstance(cards, list):
            raise ValueError(f"{cards_path} must contain a `cards` list.")
        nodes: dict[str, CweNode] = {}
        for card in cards:
            cwe_id = str(card["cwe_id"])
            nodes[cwe_id] = CweNode(
                cwe_id=cwe_id,
                name=str(card.get("name") or ""),
                description=str(card.get("description") or ""),
                abstraction=str(card.get("abstraction") or ""),
                parents=tuple(str(item) for item in card.get("parents") or []),
                children=tuple(str(item) for item in card.get("children") or []),
            )
        return cls(nodes=nodes, version=artifact_version, view_id=artifact_view_id)

    def card(self, cwe_id: str, *, detail: str = "skeleton") -> dict[str, Any]:
        node = self._node(cwe_id)
        payload = {
            "cwe_id": node.cwe_id,
            "name": node.name,
            "abstraction": node.abstraction,
            "children_count": len(node.children),
            "deprecated": node.deprecated,
        }
        if detail in {"card", "full"}:
            payload["description"] = node.description[:600]
            payload["parents"] = list(node.parents)
            payload["children"] = list(node.children)
        if detail == "full":
            payload["description"] = node.description
        return payload

    def model_card(self, cwe_id: str, *, include_description: bool = True) -> dict[str, Any]:
        node = self._node(cwe_id)
        payload: dict[str, Any] = {
            "cwe_id": node.cwe_id,
            "name": node.name,
            "abstraction": node.abstraction,
            "children_count": len(
                [child for child in node.children if not self.nodes[child].deprecated]
            ),
        }
        if include_description:
            payload["description"] = node.description[:600]
        return payload

    def children(self, cwe_id: str) -> list[str]:
        return list(self._node(cwe_id).children)

    def parents(self, cwe_id: str) -> list[str]:
        return list(self._node(cwe_id).parents)

    def siblings(self, cwe_id: str) -> list[str]:
        siblings: set[str] = set()
        for parent in self.parents(cwe_id):
            siblings.update(self.children(parent))
        siblings.discard(cwe_id)
        return sorted(siblings, key=_cwe_sort_key)

    def shortest_active_root_path(self, cwe_id: str) -> list[str] | None:
        if cwe_id not in self.nodes:
            return None
        queue: deque[tuple[str, list[str]]] = deque([(cwe_id, [cwe_id])])
        seen = {cwe_id}
        while queue:
            node_id, reverse_path = queue.popleft()
            if node_id in ACTIVE_ROOTS:
                return list(reversed(reverse_path))
            for parent in self.parents(node_id):
                if parent in seen:
                    continue
                seen.add(parent)
                queue.append((parent, [*reverse_path, parent]))
        return None

    def verify_path(self, path: list[str]) -> dict[str, Any]:
        warnings: list[str] = []
        if not path:
            return {"status": "fail", "warnings": ["empty_path"]}
        if path[0] not in ACTIVE_ROOTS:
            warnings.append("path_does_not_start_from_active_root")
        for cwe_id in path:
            if cwe_id not in self.nodes:
                return {"status": "fail", "warnings": [f"unknown_cwe:{cwe_id}"]}
            if self.nodes[cwe_id].deprecated:
                warnings.append(f"deprecated_node:{cwe_id}")
        for parent, child in zip(path, path[1:]):
            if child not in self.children(parent):
                return {
                    "status": "fail",
                    "warnings": [*warnings, f"broken_edge:{parent}->{child}"],
                }
        return {
            "status": "pass" if not warnings else "need_review",
            "warnings": warnings,
            "selected_cwe": path[-1],
            "decision_path": path,
        }

    def _node(self, cwe_id: str) -> CweNode:
        if cwe_id not in self.nodes:
            raise KeyError(f"Unknown CWE id: {cwe_id}")
        return self.nodes[cwe_id]


class CweToolRuntime:
    def __init__(self, graph: CweGraph, config: TraversalCweConfig) -> None:
        if not isinstance(config, TraversalCweConfig):
            raise TypeError("CweToolRuntime requires TraversalCweConfig.")
        self.graph = graph
        self.config = config
        self.state = CweToolState()

    def list_active_roots(self) -> dict[str, Any]:
        return self._record("list_active_roots", {}, self._list_active_roots)

    def expand_node(self, cwe_id: str) -> dict[str, Any]:
        return self._record("expand_node", {"cwe_id": cwe_id}, lambda: self._expand_node(cwe_id))

    def get_sibling_cards(self, cwe_id: str) -> dict[str, Any]:
        return self._record(
            "get_sibling_cards",
            {"cwe_id": cwe_id},
            lambda: self._get_sibling_cards(cwe_id),
        )

    def preview_cwe_path(self, cwe_id: str) -> dict[str, Any]:
        return self._record(
            "preview_cwe_path",
            {"cwe_id": cwe_id},
            lambda: self._preview_cwe_path(cwe_id),
        )

    def preview_candidate_paths(self, cwe_ids: list[str]) -> dict[str, Any]:
        return self._record(
            "preview_candidate_paths",
            {"cwe_ids": cwe_ids},
            lambda: self._preview_candidate_paths(cwe_ids),
        )

    def auto_validate_decision(
        self,
        decision: dict[str, Any],
        *,
        expected_issue_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        validation = self._validate_selected_paths(
            decision,
            expected_issue_ids=expected_issue_ids,
        )
        self.state.auto_path_validation = validation
        self.state.traces.append(
            ToolCallTrace(
                tool_name="auto_verify_selected_path",
                request={
                    "decision": decision.get("decision"),
                    "cwe_id": decision.get("cwe_id"),
                    "issue_cwes": decision.get("issue_cwes") or [],
                },
                response=validation,
            )
        )
        if decision.get("decision") == "stop" and validation["status"] != "pass":
            decision["decision"] = "need_review"
            decision["confidence"] = "low"
            decision["cwe_id"] = None
            decision["issue_cwes"] = []
        return decision

    def _record_path_validation(
        self,
        *,
        path: list[str],
        tool_name: str,
        request: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        response = self.graph.verify_path(path)
        self.state.traces.append(
            ToolCallTrace(
                tool_name=tool_name,
                request=request or {"path": path},
                response=response,
            )
        )
        return response

    def to_trace(self) -> dict[str, Any]:
        return {
            "method": "traversal",
            "path": list(self.state.path),
            "current_frontier": sorted(self.state.current_frontier, key=_cwe_sort_key),
            "tool_calls": self.state.tool_calls,
            "invalid_tool_calls": self.state.invalid_tool_calls,
            "backtracks": self.state.backtracks,
            "preview_paths": {
                cwe_id: list(path)
                for cwe_id, path in sorted(
                    self.state.preview_paths.items(),
                    key=lambda item: _cwe_sort_key(item[0]),
                )
            },
            "auto_path_validation": dict(self.state.auto_path_validation),
            "traces": [trace.model_dump() for trace in self.state.traces],
        }

    def _record(self, tool_name: str, request: dict[str, Any], func: Any) -> dict[str, Any]:
        response = self._guarded_call(func)
        self.state.traces.append(
            ToolCallTrace(tool_name=tool_name, request=request, response=response)
        )
        return response

    def _guarded_call(self, func: Any) -> dict[str, Any]:
        if self.state.tool_calls >= self.config.max_tool_calls:
            return self._invalid("tool_call_budget_exceeded")
        self.state.tool_calls += 1
        try:
            return func()
        except KeyError as exc:
            return self._invalid("unknown_cwe", detail=str(exc))

    def _invalid(self, error: str, *, detail: str | None = None) -> dict[str, Any]:
        self.state.invalid_tool_calls += 1
        return {
            "ok": False,
            "error": error,
            "detail": detail or "",
            "allowed_frontier": sorted(self.state.current_frontier, key=_cwe_sort_key),
            "allowed_root_restarts": sorted(
                [root for root in ACTIVE_ROOTS if root in self.state.visible_nodes],
                key=_cwe_sort_key,
            ),
            "current_path": list(self.state.path),
            "remaining_invalid_retries": max(
                0, self.config.invalid_tool_call_retries - self.state.invalid_tool_calls
            ),
            "instruction": (
                "This tool call was not applied. Continue with a valid visible node, "
                "use preview_candidate_paths for stateless candidate comparison, or "
                "return need_review if the total tool-call budget is exhausted."
            ),
        }

    def _list_active_roots(self) -> dict[str, Any]:
        roots = [root for root in ACTIVE_ROOTS if root in self.graph.nodes]
        self.state.current_frontier = set(roots)
        self.state.visible_nodes.update(roots)
        return {
            "roots": [
                self.graph.model_card(root, include_description=True)
                for root in roots
            ],
            "instruction": (
                "Choose one root to expand, or stop only if a root already fits "
                "the verified code evidence. If a later branch proves wrong, "
                "expand one returned root to restart from that root."
            ),
        }

    def _expand_node(self, cwe_id: str) -> dict[str, Any]:
        if cwe_id not in self.graph.nodes:
            return self._invalid("unknown_cwe", detail=cwe_id)
        node = self.graph.nodes[cwe_id]
        if node.deprecated:
            return self._invalid("deprecated_node_not_allowed", detail=cwe_id)
        if not self._is_allowed_to_expand(cwe_id):
            return self._invalid("node_outside_allowed_frontier", detail=cwe_id)

        branch_restart = bool(
            self.state.path
            and cwe_id in ACTIVE_ROOTS
            and cwe_id != self.state.path[-1]
        )
        if self.state.path and cwe_id not in self.state.current_frontier:
            self.state.backtracks += 1
            if self.state.backtracks > self.config.max_backtrack:
                return self._invalid("max_backtrack_exceeded", detail=cwe_id)

        next_path = self._next_expand_path(cwe_id)
        if len(next_path) > self.config.max_depth:
            return self._invalid("max_depth_exceeded", detail=cwe_id)
        self.state.path = next_path
        children = [
            child for child in self.graph.children(cwe_id) if not self.graph.nodes[child].deprecated
        ]
        self.state.current_frontier = set(children)
        self.state.visible_nodes.add(cwe_id)
        self.state.visible_nodes.update(children)
        return {
            "current_node": self.graph.model_card(cwe_id, include_description=True),
            "children": [
                self.graph.model_card(child, include_description=True)
                for child in children
            ],
            "current_path": list(self.state.path),
            "branch_restart": branch_restart,
            "allowed_root_restarts": sorted(
                [root for root in ACTIVE_ROOTS if root in self.state.visible_nodes and root != cwe_id],
                key=_cwe_sort_key,
            ),
            "remaining_backtracks": max(0, self.config.max_backtrack - self.state.backtracks),
            "instruction": (
                "If one child better matches the verified code evidence, expand that child. "
                "If no child improves the match, use current_node as the selected CWE and stop. "
                "If this branch no longer matches, expand one allowed_root_restarts id "
                "to restart from that root; do not expand an unseen descendant directly."
            ),
        }

    def _next_expand_path(self, cwe_id: str) -> list[str]:
        if not self.state.path:
            return [cwe_id]
        if cwe_id in ACTIVE_ROOTS:
            return [cwe_id]
        if cwe_id == self.state.path[-1]:
            return list(self.state.path)
        if cwe_id in self.state.current_frontier:
            return [*self.state.path, cwe_id]
        if cwe_id in self.state.path:
            return self.state.path[: self.state.path.index(cwe_id) + 1]
        path = self.graph.shortest_active_root_path(cwe_id)
        if path:
            return path
        return [cwe_id]

    def _get_sibling_cards(self, cwe_id: str) -> dict[str, Any]:
        if cwe_id not in self.state.path and cwe_id not in self.state.visible_nodes:
            return self._invalid("sibling_query_outside_visible_scope", detail=cwe_id)
        siblings = [item for item in self.graph.siblings(cwe_id) if not self.graph.nodes[item].deprecated]
        self.state.visible_nodes.update(siblings)
        return {
            "siblings": [
                self.graph.model_card(item, include_description=True)
                for item in siblings
            ],
            "instruction": "Use siblings only to challenge close alternatives; do not switch without code evidence.",
        }

    def _preview_cwe_path(self, cwe_id: str) -> dict[str, Any]:
        if not self.state.current_frontier and not self.state.visible_nodes:
            return self._invalid("must_list_active_roots_first", detail=cwe_id)
        candidate = _normalize_cwe_candidate(cwe_id)
        if not candidate:
            return self._invalid("invalid_cwe_id", detail=str(cwe_id))
        payload = self._preview_path_payload(candidate)
        if payload.get("ok") is False:
            return self._invalid(str(payload.get("error") or "preview_failed"), detail=candidate)
        return {
            **payload,
            "instruction": (
                "Use this as a candidate-path preview only. Select it only if every "
                "step and the final card match the current code evidence better than "
                "the current traversal branch. The runtime will verify the selected "
                "path after your final response."
            ),
        }

    def _preview_candidate_paths(self, cwe_ids: Any) -> dict[str, Any]:
        if not self.state.current_frontier and not self.state.visible_nodes:
            return self._invalid("must_list_active_roots_first")
        requested = _coerce_cwe_id_list(cwe_ids)
        if not requested:
            return self._invalid("no_valid_cwe_ids", detail=str(cwe_ids))
        candidates: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        for cwe_id in requested[:6]:
            payload = self._preview_path_payload(cwe_id)
            if payload.get("ok") is False:
                errors.append(
                    {
                        "cwe_id": cwe_id,
                        "error": payload.get("error"),
                        "detail": payload.get("detail", ""),
                    }
                )
            else:
                candidates.append(payload)
        return {
            "candidates": candidates,
            "errors": errors,
            "omitted": requested[6:],
            "instruction": (
                "Compare these candidate paths without changing current_path. "
                "If a candidate path and final card match the code evidence, select "
                "that CWE in the final response. Use expand_node only when deeper "
                "children on one candidate path must be inspected."
            ),
        }

    def _preview_path_payload(self, cwe_id: str) -> dict[str, Any]:
        if cwe_id not in self.graph.nodes:
            return {"ok": False, "error": "unknown_cwe", "detail": cwe_id}
        if self.graph.nodes[cwe_id].deprecated:
            return {"ok": False, "error": "deprecated_node_not_allowed", "detail": cwe_id}
        path = self.graph.shortest_active_root_path(cwe_id)
        if not path:
            return {"ok": False, "error": "no_active_root_path", "detail": cwe_id}
        self.state.preview_paths[cwe_id] = path
        self.state.visible_nodes.update(path)
        target = self.graph.nodes[cwe_id]
        target_children = [
            child for child in target.children if not self.graph.nodes[child].deprecated
        ]
        self.state.visible_nodes.update(target_children)
        return {
            "candidate_cwe": cwe_id,
            "path": path,
            "cards": [
                self.graph.model_card(path_cwe_id, include_description=True)
                for path_cwe_id in path
            ],
            "target_children": [
                self.graph.model_card(child, include_description=True)
                for child in target_children
            ],
            "path_validation": self.graph.verify_path(path),
        }

    def _validate_selected_paths(
        self,
        decision: dict[str, Any],
        *,
        expected_issue_ids: list[str] | None,
    ) -> dict[str, Any]:
        candidates = self._selected_cwes_from_decision(decision)
        if not candidates:
            return {
                "status": "not_checked",
                "selected_cwe": None,
                "decision_path": [],
                "path_source": "none",
                "warnings": ["no_selected_cwe"],
            }
        validations = {
            cwe_id: self._validate_single_selected_path(cwe_id)
            for cwe_id in candidates
        }
        issue_validations = self._issue_cwe_validations(decision, validations)
        statuses = [item["status"] for item in validations.values()]
        if any(status == "fail" for status in statuses):
            status = "fail"
        elif any(status in {"need_review", "not_checked"} for status in statuses):
            status = "need_review"
        else:
            status = "pass"
        first = validations[candidates[0]]
        if len(candidates) == 1:
            warnings = list(first.get("warnings") or [])
        else:
            warnings = [
                f"{cwe_id}:{warning}"
                for cwe_id, item in validations.items()
                for warning in item.get("warnings") or []
            ]
        selected_cwe = first.get("selected_cwe") if len(candidates) == 1 else None
        decision_path = first.get("decision_path") if len(candidates) == 1 else []
        path_source = first.get("path_source") if len(candidates) == 1 else "none"
        issue_set_validation = self._validate_issue_set(
            decision,
            expected_issue_ids=expected_issue_ids,
        )
        if issue_set_validation["status"] == "fail":
            status = "fail"
            warnings.extend(issue_set_validation["warnings"])
        return {
            "status": status,
            "selected_cwe": selected_cwe,
            "decision_path": decision_path or [],
            "path_source": path_source or "none",
            "warnings": warnings,
            "validated_cwes": validations,
            "issue_cwe_validations": issue_validations,
            "issue_set_validation": issue_set_validation,
        }

    @staticmethod
    def _validate_issue_set(
        decision: dict[str, Any],
        *,
        expected_issue_ids: list[str] | None,
    ) -> dict[str, Any]:
        if decision.get("decision") != "stop" or expected_issue_ids is None:
            return {
                "status": "not_checked",
                "expected_issue_ids": list(expected_issue_ids or []),
                "actual_issue_ids": [],
                "warnings": [],
            }
        actual_issue_ids = [
            str(item.get("issue_id") or "").strip()
            for item in decision.get("issue_cwes") or []
            if isinstance(item, dict)
        ]
        expected = list(expected_issue_ids)
        missing = sorted(set(expected) - set(actual_issue_ids))
        unexpected = sorted(set(actual_issue_ids) - set(expected))
        duplicate = sorted(
            issue_id
            for issue_id in set(actual_issue_ids)
            if actual_issue_ids.count(issue_id) > 1
        )
        order_mismatch = (
            not missing
            and not unexpected
            and not duplicate
            and actual_issue_ids != expected
        )
        warnings: list[str] = []
        if missing:
            warnings.append(f"missing_issue_ids:{missing}")
        if unexpected:
            warnings.append(f"unexpected_issue_ids:{unexpected}")
        if duplicate:
            warnings.append(f"duplicate_issue_ids:{duplicate}")
        if order_mismatch:
            warnings.append("issue_order_mismatch")
        return {
            "status": "fail" if warnings else "pass",
            "expected_issue_ids": expected,
            "actual_issue_ids": actual_issue_ids,
            "warnings": warnings,
        }

    def _validate_single_selected_path(self, selected: str) -> dict[str, Any]:
        if selected not in self.state.visible_nodes and selected not in self.state.path:
            return {
                "status": "fail",
                "selected_cwe": selected,
                "decision_path": [],
                "path_source": "not_visible",
                "warnings": ["selected_cwe_was_not_returned_by_tools"],
            }
        path: list[str] | None = None
        source = "none"
        if self.state.path and self.state.path[-1] == selected:
            path = list(self.state.path)
            source = "current_path"
        elif selected in self.state.preview_paths:
            path = list(self.state.preview_paths[selected])
            source = "preview_cwe_path"
        else:
            shortest = self.graph.shortest_active_root_path(selected)
            if shortest:
                path = shortest
                source = "visible_node_shortest_path"
        if not path:
            return {
                "status": "fail",
                "selected_cwe": selected,
                "decision_path": [],
                "path_source": source,
                "warnings": ["no_active_root_path"],
            }
        verified = self.graph.verify_path(path)
        return {
            "status": verified["status"],
            "selected_cwe": verified.get("selected_cwe"),
            "decision_path": verified.get("decision_path") or path,
            "path_source": source,
            "warnings": verified.get("warnings") or [],
        }

    def _selected_cwes_from_decision(self, decision: dict[str, Any]) -> list[str]:
        candidates: list[str] = []
        for issue in decision.get("issue_cwes") or []:
            if isinstance(issue, dict):
                cwe_id = _normalize_cwe_candidate(issue.get("cwe_id"))
                if cwe_id:
                    candidates.append(cwe_id)
        cwe_id = _normalize_cwe_candidate(decision.get("cwe_id"))
        if cwe_id:
            candidates.append(cwe_id)
        deduped: list[str] = []
        seen: set[str] = set()
        for candidate in candidates:
            if candidate and candidate not in seen:
                deduped.append(candidate)
                seen.add(candidate)
        return deduped

    def _issue_cwe_validations(
        self,
        decision: dict[str, Any],
        validations: dict[str, dict[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        issue_validations: dict[str, dict[str, Any]] = {}
        for issue in decision.get("issue_cwes") or []:
            if not isinstance(issue, dict):
                continue
            issue_id = str(issue.get("issue_id") or "").strip()
            cwe_id = str(issue.get("cwe_id") or "").strip()
            if issue_id and cwe_id and cwe_id in validations:
                issue_validations[issue_id] = validations[cwe_id]
        return issue_validations

    def _nearby_allowed_nodes(self) -> set[str]:
        if not self.state.path:
            return set(ACTIVE_ROOTS)
        current = self.state.path[-1]
        nearby = set(self.graph.children(current))
        nearby.update(self.graph.parents(current))
        nearby.update(self.graph.siblings(current))
        nearby.update(self.state.current_frontier)
        nearby.update(self.state.path)
        return nearby

    def _is_allowed_to_expand(self, cwe_id: str) -> bool:
        if not self.state.path:
            return cwe_id in self.state.current_frontier or cwe_id in ACTIVE_ROOTS
        if cwe_id in self.state.current_frontier:
            return True
        if cwe_id in ACTIVE_ROOTS and cwe_id in self.state.visible_nodes:
            return True
        return cwe_id in self._nearby_allowed_nodes() and self.config.max_branch_distance >= 1


def build_cwe_context_check_trace(
    *,
    evidence_profile: dict[str, Any],
    graph: CweGraph,
    config: TraversalCweConfig,
) -> dict[str, Any]:
    runtime = CweToolRuntime(graph, config)
    runtime.list_active_roots()

    dataset_cwes = evidence_profile.get("metadata_evidence", {}).get("dataset_cwe_id") or []
    weak_prior_path: list[str] | None = None
    selected_prior: str | None = None
    for cwe_id in dataset_cwes:
        weak_prior_path = graph.shortest_active_root_path(str(cwe_id))
        if weak_prior_path:
            selected_prior = str(cwe_id)
            break

    if weak_prior_path:
        for cwe_id in weak_prior_path[: config.max_depth]:
            runtime.expand_node(cwe_id)
        runtime._record_path_validation(
            path=weak_prior_path[: config.max_depth],
            tool_name="auto_verify_dataset_prior_path",
        )
        decision = "weak_prior_path_preview"
    else:
        decision = "roots_only_no_supported_original_cwe_path"

    return {
        "schema_version": "flow4.cwe_context_check.v1",
        "sample_id": evidence_profile["sample_id"],
        "decision": decision,
        "selected_dataset_cwe": selected_prior,
        "tool_policy": {
            "max_tool_calls": config.max_tool_calls,
            "max_depth": config.max_depth,
            "max_backtrack": config.max_backtrack,
            "max_branch_distance": config.max_branch_distance,
            "invalid_tool_call_retries": config.invalid_tool_call_retries,
        },
        "trace": runtime.to_trace(),
    }


def make_langchain_cwe_tools(runtime: CweToolRuntime) -> list[Any]:
    from langchain_core.tools import tool

    @tool
    def list_active_roots() -> dict[str, Any]:
        """List the active top-level CWE View-1000 roots available for traversal."""
        return runtime.list_active_roots()

    @tool
    def expand_node(cwe_id: str) -> dict[str, Any]:
        """Expand an allowed CWE node; visible active roots can restart traversal."""
        return runtime.expand_node(cwe_id)

    @tool
    def get_sibling_cards(cwe_id: str) -> dict[str, Any]:
        """Return sibling CWE cards for a visible node to support sibling challenge."""
        return runtime.get_sibling_cards(cwe_id)

    @tool
    def preview_cwe_path(cwe_id: str) -> dict[str, Any]:
        """Preview an explicitly supplied CWE ID path and cards from an active root."""
        return runtime.preview_cwe_path(cwe_id)

    @tool
    def preview_candidate_paths(cwe_ids: list[str]) -> dict[str, Any]:
        """Preview several CWE candidate paths without changing current traversal state."""
        return runtime.preview_candidate_paths(cwe_ids)

    return [
        list_active_roots,
        expand_node,
        get_sibling_cards,
        preview_cwe_path,
        preview_candidate_paths,
    ]
