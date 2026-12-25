from __future__ import annotations

import hashlib
import json
import shutil
from collections import deque
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET


TRAVERSAL_CWE_VERSION = "4.20"
TRAVERSAL_VIEW_ID = "1000"
INDEX_FILENAME = "cwe_index_4.20.json"
DAG_FILENAME = "cwe_dag_view_1000.json"
LEAF_FILENAME = "cwe_leaf_nodes_view_1000.json"
MODEL_CARDS_FILENAME = "cwe_model_cards_view_1000.json"
SUMMARY_FILENAME = "build_summary.json"
REQUIRED_FILENAMES = (
    INDEX_FILENAME,
    DAG_FILENAME,
    LEAF_FILENAME,
    MODEL_CARDS_FILENAME,
    SUMMARY_FILENAME,
)


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _clean_text(element: ET.Element | None) -> str:
    if element is None:
        return ""
    return " ".join("".join(element.itertext()).split())


def _child(element: ET.Element, name: str) -> ET.Element | None:
    return next((item for item in element if _local_name(item.tag) == name), None)


def _cwe_id(value: Any) -> str:
    text = str(value or "").strip().upper().removeprefix("CWE-")
    if not text.isdigit():
        raise ValueError(f"Invalid CWE id: {value!r}")
    return f"CWE-{int(text)}"


def _sort_key(cwe_id: str) -> int:
    return int(cwe_id.removeprefix("CWE-"))


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _validate_dag(node_ids: set[str], edges: set[tuple[str, str]]) -> None:
    children: dict[str, list[str]] = {cwe_id: [] for cwe_id in node_ids}
    indegree = {cwe_id: 0 for cwe_id in node_ids}
    for parent_id, child_id in edges:
        if parent_id not in node_ids or child_id not in node_ids:
            raise ValueError(
                f"View-{TRAVERSAL_VIEW_ID} edge references a non-Weakness node: "
                f"{parent_id}->{child_id}"
            )
        children[parent_id].append(child_id)
        indegree[child_id] += 1
    queue = deque(
        sorted(
            (cwe_id for cwe_id, degree in indegree.items() if degree == 0),
            key=_sort_key,
        )
    )
    visited = 0
    while queue:
        cwe_id = queue.popleft()
        visited += 1
        for child_id in children[cwe_id]:
            indegree[child_id] -= 1
            if indegree[child_id] == 0:
                queue.append(child_id)
    if visited != len(node_ids):
        cyclic = sorted(
            (cwe_id for cwe_id, degree in indegree.items() if degree > 0),
            key=_sort_key,
        )
        raise ValueError(f"CWE View-{TRAVERSAL_VIEW_ID} contains a cycle: {cyclic[:20]}")


def _parse_xml(
    xml_path: Path,
) -> tuple[
    str,
    dict[str, dict[str, str]],
    dict[str, dict[str, str]],
    set[tuple[str, str]],
]:
    if not xml_path.is_file():
        raise FileNotFoundError(f"CWE XML not found: {xml_path}")
    root = ET.parse(xml_path).getroot()
    version = str(root.attrib.get("Version") or "").strip()
    if version != TRAVERSAL_CWE_VERSION:
        raise ValueError(
            f"Traversal builder requires CWE {TRAVERSAL_CWE_VERSION}, got {version!r}."
        )
    weakness_section = next(
        (item for item in root if _local_name(item.tag) == "Weaknesses"),
        None,
    )
    if weakness_section is None:
        raise ValueError(f"CWE XML has no Weaknesses section: {xml_path}")
    category_section = next(
        (item for item in root if _local_name(item.tag) == "Categories"),
        None,
    )
    if category_section is None:
        raise ValueError(f"CWE XML has no Categories section: {xml_path}")

    weaknesses: dict[str, dict[str, str]] = {}
    edges: set[tuple[str, str]] = set()
    for weakness in weakness_section:
        if _local_name(weakness.tag) != "Weakness":
            raise ValueError(f"Unexpected node in Weaknesses: {_local_name(weakness.tag)}")
        cwe_id = _cwe_id(weakness.attrib.get("ID"))
        if cwe_id in weaknesses:
            raise ValueError(f"Duplicate Weakness id: {cwe_id}")
        name = str(weakness.attrib.get("Name") or "").strip()
        description = _clean_text(_child(weakness, "Description"))
        abstraction = str(weakness.attrib.get("Abstraction") or "").strip()
        status = str(weakness.attrib.get("Status") or "").strip()
        if not name or not description or not abstraction or not status:
            raise ValueError(f"Incomplete traversal card fields for {cwe_id}")
        weaknesses[cwe_id] = {
            "name": name,
            "description": description,
            "abstraction": abstraction,
            "status": status,
        }
        related_section = _child(weakness, "Related_Weaknesses")
        for relation in list(related_section or []):
            if _local_name(relation.tag) != "Related_Weakness":
                continue
            if relation.attrib.get("View_ID") != TRAVERSAL_VIEW_ID:
                continue
            nature = relation.attrib.get("Nature")
            related_id = _cwe_id(relation.attrib.get("CWE_ID"))
            if nature == "ChildOf":
                edges.add((related_id, cwe_id))
            elif nature == "ParentOf":
                edges.add((cwe_id, related_id))

    categories: dict[str, dict[str, str]] = {}
    for category in category_section:
        if _local_name(category.tag) != "Category":
            raise ValueError(f"Unexpected node in Categories: {_local_name(category.tag)}")
        cwe_id = _cwe_id(category.attrib.get("ID"))
        if cwe_id in weaknesses or cwe_id in categories:
            raise ValueError(f"Duplicate CWE index id: {cwe_id}")
        name = str(category.attrib.get("Name") or "").strip()
        description = _clean_text(_child(category, "Summary"))
        if not name or not description:
            raise ValueError(f"Incomplete metadata index fields for Category {cwe_id}")
        categories[cwe_id] = {"name": name, "description": description}

    _validate_dag(set(weaknesses), edges)
    return version, weaknesses, categories, edges


def build_traversal_artifacts(*, xml_path: Path, output_dir: Path) -> dict[str, Any]:
    version, weaknesses, categories, edges = _parse_xml(xml_path)
    parent_ids: dict[str, list[str]] = {cwe_id: [] for cwe_id in weaknesses}
    child_ids: dict[str, list[str]] = {cwe_id: [] for cwe_id in weaknesses}
    for parent_id, child_id in edges:
        parent_ids[child_id].append(parent_id)
        child_ids[parent_id].append(child_id)
    for mapping in (parent_ids, child_ids):
        for cwe_id in mapping:
            mapping[cwe_id].sort(key=_sort_key)
    sorted_ids = sorted(weaknesses, key=_sort_key)

    weakness_index = {
        cwe_id: {
            "name": weaknesses[cwe_id]["name"],
            "description": weaknesses[cwe_id]["description"],
        }
        for cwe_id in sorted_ids
    }
    index = dict(
        sorted(
            {**weakness_index, **categories}.items(),
            key=lambda item: _sort_key(item[0]),
        )
    )
    dag = {
        "version": version,
        "view_id": TRAVERSAL_VIEW_ID,
        "edge_type": "parent_to_child",
        "nodes": {
            cwe_id: {
                "name": weaknesses[cwe_id]["name"],
                "description": weaknesses[cwe_id]["description"],
                "abstraction": weaknesses[cwe_id]["abstraction"],
            }
            for cwe_id in sorted_ids
        },
        "edges": [
            [parent_id, child_id]
            for parent_id, child_id in sorted(
                edges,
                key=lambda edge: (_sort_key(edge[0]), _sort_key(edge[1])),
            )
        ],
    }
    leaf_ids = [cwe_id for cwe_id in sorted_ids if not child_ids[cwe_id]]
    leaf_nodes = {
        "version": version,
        "view_id": TRAVERSAL_VIEW_ID,
        "leaf_nodes": [
            {
                "cwe_id": cwe_id,
                "name": weaknesses[cwe_id]["name"],
                "description": weaknesses[cwe_id]["description"],
            }
            for cwe_id in leaf_ids
        ],
    }
    model_cards = {
        "version": version,
        "view_id": TRAVERSAL_VIEW_ID,
        "cards": [
            {
                "cwe_id": cwe_id,
                "name": weaknesses[cwe_id]["name"],
                "description": weaknesses[cwe_id]["description"],
                "abstraction": weaknesses[cwe_id]["abstraction"],
                "parents": parent_ids[cwe_id],
                "children": child_ids[cwe_id],
            }
            for cwe_id in sorted_ids
        ],
    }
    summary = {
        "schema_version": "diagvul.cwe_traversal_build.v1",
        "cwe_version": version,
        "view_id": TRAVERSAL_VIEW_ID,
        "source_xml": str(xml_path.resolve()),
        "source_xml_sha256": hashlib.sha256(xml_path.read_bytes()).hexdigest(),
        "weaknesses": len(weaknesses),
        "categories": len(categories),
        "index_entries": len(index),
        "edges": len(edges),
        "leaf_nodes": len(leaf_ids),
        "deprecated_weaknesses": sum(
            value["status"].casefold() == "deprecated" for value in weaknesses.values()
        ),
    }

    temp_dir = output_dir.parent / f".{output_dir.name}.building"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir(parents=True)
    try:
        _write_json(temp_dir / INDEX_FILENAME, index)
        _write_json(temp_dir / DAG_FILENAME, dag)
        _write_json(temp_dir / LEAF_FILENAME, leaf_nodes)
        _write_json(temp_dir / MODEL_CARDS_FILENAME, model_cards)
        _write_json(temp_dir / SUMMARY_FILENAME, summary)
        check_traversal_artifacts(temp_dir)
        if output_dir.exists():
            shutil.rmtree(output_dir)
        temp_dir.replace(output_dir)
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    return {**summary, "output_dir": str(output_dir)}


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid traversal artifact {path}: {exc}") from exc


def check_traversal_artifacts(artifacts_dir: Path) -> dict[str, Any]:
    missing = [name for name in REQUIRED_FILENAMES if not (artifacts_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing traversal artifacts in {artifacts_dir}: {missing}")
    index = _load_json(artifacts_dir / INDEX_FILENAME)
    dag = _load_json(artifacts_dir / DAG_FILENAME)
    leaf_nodes = _load_json(artifacts_dir / LEAF_FILENAME)
    model_cards = _load_json(artifacts_dir / MODEL_CARDS_FILENAME)
    summary = _load_json(artifacts_dir / SUMMARY_FILENAME)
    for label, payload in {
        DAG_FILENAME: dag,
        LEAF_FILENAME: leaf_nodes,
        MODEL_CARDS_FILENAME: model_cards,
    }.items():
        if payload.get("version") != TRAVERSAL_CWE_VERSION:
            raise ValueError(f"{label} is not CWE {TRAVERSAL_CWE_VERSION}")
        if payload.get("view_id") != TRAVERSAL_VIEW_ID:
            raise ValueError(f"{label} is not View-{TRAVERSAL_VIEW_ID}")
    if summary.get("cwe_version") != TRAVERSAL_CWE_VERSION:
        raise ValueError(f"{SUMMARY_FILENAME} is not CWE {TRAVERSAL_CWE_VERSION}")

    index_ids = set(index)
    dag_ids = set(dag.get("nodes") or {})
    cards = model_cards.get("cards")
    leaves = leaf_nodes.get("leaf_nodes")
    if not isinstance(cards, list) or not isinstance(leaves, list):
        raise ValueError("Traversal cards and leaf_nodes must be lists.")
    card_ids = [str(card.get("cwe_id") or "") for card in cards]
    if len(card_ids) != len(set(card_ids)):
        raise ValueError("Traversal model cards contain duplicate CWE ids.")
    if dag_ids != set(card_ids):
        raise ValueError("Traversal DAG and model-card Weakness ids do not match.")
    if not dag_ids.issubset(index_ids):
        raise ValueError("Traversal metadata index omits DAG Weakness ids.")
    edges = {
        (str(edge[0]), str(edge[1]))
        for edge in dag.get("edges") or []
        if isinstance(edge, list) and len(edge) == 2
    }
    if len(edges) != len(dag.get("edges") or []):
        raise ValueError("Traversal DAG contains duplicate or malformed edges.")
    _validate_dag(dag_ids, edges)
    cards_by_id = {str(card["cwe_id"]): card for card in cards}
    for parent_id, child_id in edges:
        if child_id not in cards_by_id[parent_id].get("children", []):
            raise ValueError(f"Model cards omit child edge {parent_id}->{child_id}")
        if parent_id not in cards_by_id[child_id].get("parents", []):
            raise ValueError(f"Model cards omit parent edge {parent_id}->{child_id}")
    expected_leaves = {cwe_id for cwe_id, card in cards_by_id.items() if not card["children"]}
    actual_leaves = {str(item.get("cwe_id") or "") for item in leaves}
    if expected_leaves != actual_leaves:
        raise ValueError("Traversal leaf-node ids do not match model cards.")
    expected_counts = {
        "weaknesses": len(dag_ids),
        "categories": len(index_ids - dag_ids),
        "index_entries": len(index_ids),
        "edges": len(edges),
        "leaf_nodes": len(actual_leaves),
    }
    mismatches = {
        key: {"summary": summary.get(key), "actual": value}
        for key, value in expected_counts.items()
        if summary.get(key) != value
    }
    if mismatches:
        raise ValueError(f"Traversal build-summary counts do not match artifacts: {mismatches}")
    return {
        "ok": True,
        "artifacts_dir": str(artifacts_dir),
        "cwe_version": TRAVERSAL_CWE_VERSION,
        "view_id": TRAVERSAL_VIEW_ID,
        **expected_counts,
    }
