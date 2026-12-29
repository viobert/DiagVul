from __future__ import annotations

import json
import math
import os
import asyncio
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np
import yaml

from .models import CweDocument
from .vllm import AsyncVllmClient, VllmClientConfig


TEXT_FILENAME = "cwe_text.jsonl"
META_FILENAME = "cwe_meta.json"
GRAPH_FILENAME = "cwe_graph.json"
EMBEDDING_FILENAME = "cwe_semantic_embeddings.npz"
SUMMARY_FILENAME = "build_summary.json"
BM25_DIRNAME = "bm25"
BM25_FILENAME = "index.json"
REQUIRED_ARTIFACTS = (
    TEXT_FILENAME,
    META_FILENAME,
    GRAPH_FILENAME,
    EMBEDDING_FILENAME,
    SUMMARY_FILENAME,
    f"{BM25_DIRNAME}/{BM25_FILENAME}",
)
ALLOWED_MAPPING_USAGE = {"Allowed", "Allowed-with-Review"}
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_+.#-]+")


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _clean_text(element: ET.Element | None) -> str:
    if element is None:
        return ""
    return " ".join("".join(element.itertext()).split())


def _child(element: ET.Element, name: str) -> ET.Element | None:
    return next((item for item in element if _local_name(item.tag) == name), None)


def _children(element: ET.Element | None, name: str) -> list[ET.Element]:
    if element is None:
        return []
    return [item for item in element if _local_name(item.tag) == name]


def _path(element: ET.Element, *names: str) -> ET.Element | None:
    current: ET.Element | None = element
    for name in names:
        if current is None:
            return None
        current = _child(current, name)
    return current


def _cwe_sort_key(cwe_id: str) -> tuple[int, str]:
    suffix = cwe_id.removeprefix("CWE-")
    return (int(suffix), cwe_id) if suffix.isdigit() else (10**9, cwe_id)


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_PATTERN.findall(text)]


def _alternate_terms(weakness: ET.Element) -> tuple[list[str], list[str]]:
    terms: list[str] = []
    descriptions: list[str] = []
    for item in _children(_path(weakness, "Alternate_Terms"), "Alternate_Term"):
        term = _clean_text(_child(item, "Term"))
        description = _clean_text(_child(item, "Description"))
        if term:
            terms.append(term)
        if description:
            descriptions.append(description)
    return terms, descriptions


def _repeated_text(weakness: ET.Element, section: str, item: str) -> list[str]:
    return [
        text
        for element in _children(_path(weakness, section), item)
        if (text := _clean_text(element))
    ]


def _mapping_usage(weakness: ET.Element) -> str:
    return _clean_text(_path(weakness, "Mapping_Notes", "Usage"))


def _parse_catalog(xml_path: Path) -> tuple[list[CweDocument], dict[str, Any], dict[str, Any], dict[str, Any]]:
    if not xml_path.is_file():
        raise FileNotFoundError(f"CWE XML not found: {xml_path}")
    root = ET.parse(xml_path).getroot()
    version = str(root.attrib.get("Version") or "").strip()
    if not version:
        raise ValueError(f"CWE XML root has no Version attribute: {xml_path}")

    documents: list[CweDocument] = []
    metadata: dict[str, dict[str, Any]] = {}
    weakness_elements: dict[str, ET.Element] = {}
    kind_counts: Counter[str] = Counter()
    mapping_counts: Counter[str] = Counter()

    for section in root:
        section_kind = _local_name(section.tag)
        if section_kind == "External_References":
            continue
        for node in section:
            node_id = str(node.attrib.get("ID") or "").strip()
            if not node_id:
                raise ValueError(f"{_local_name(node.tag)} node is missing ID in {xml_path}")
            cwe_id = f"CWE-{node_id}"
            if cwe_id in metadata:
                raise ValueError(f"Duplicate CWE node id in XML: {cwe_id}")
            kind = _local_name(node.tag)
            status = str(node.attrib.get("Status") or "").strip()
            usage = _mapping_usage(node) if kind == "Weakness" else ""
            usable = (
                kind == "Weakness"
                and usage in ALLOWED_MAPPING_USAGE
                and status.casefold() != "deprecated"
            )
            metadata[cwe_id] = {
                "name": str(node.attrib.get("Name") or "").strip(),
                "kind": kind,
                "abstraction": str(node.attrib.get("Abstraction") or "").strip(),
                "status": status,
                "mapping_usage": usage,
                "usable_for_label": usable,
            }
            kind_counts[kind] += 1
            if kind == "Weakness":
                weakness_elements[cwe_id] = node
                mapping_counts[usage or "<missing>"] += 1
            if not usable:
                continue

            name = metadata[cwe_id]["name"]
            terms, alternate_descriptions = _alternate_terms(node)
            lexical_parts = [
                name,
                *terms,
                *_repeated_text(node, "Functional_Areas", "Functional_Area"),
                *_repeated_text(node, "Affected_Resources", "Affected_Resource"),
            ]
            semantic_parts = [
                name,
                _clean_text(_child(node, "Description")),
                _clean_text(_child(node, "Extended_Description")),
                *alternate_descriptions,
            ]
            documents.append(
                CweDocument(
                    cwe_id=cwe_id,
                    name=name,
                    lexical_text="\n".join(part for part in lexical_parts if part),
                    semantic_text="\n\n".join(part for part in semantic_parts if part),
                )
            )

    graph_sets: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: {"parents": set(), "children": set()}
    )
    for cwe_id, weakness in weakness_elements.items():
        graph_sets[cwe_id]
        for relation in _children(_path(weakness, "Related_Weaknesses"), "Related_Weakness"):
            if relation.attrib.get("View_ID") != "1000":
                continue
            nature = relation.attrib.get("Nature")
            related_id = f"CWE-{relation.attrib.get('CWE_ID', '').strip()}"
            if related_id == "CWE-" or related_id not in weakness_elements:
                raise ValueError(f"Invalid View-1000 relation from {cwe_id}: {relation.attrib}")
            if nature == "ChildOf":
                parent_id, child_id = related_id, cwe_id
            elif nature == "ParentOf":
                parent_id, child_id = cwe_id, related_id
            else:
                continue
            graph_sets[parent_id]["children"].add(child_id)
            graph_sets[child_id]["parents"].add(parent_id)

    documents.sort(key=lambda item: _cwe_sort_key(item.cwe_id))
    graph = {
        cwe_id: {
            "parents": sorted(edges["parents"], key=_cwe_sort_key),
            "children": sorted(edges["children"], key=_cwe_sort_key),
        }
        for cwe_id, edges in sorted(graph_sets.items(), key=lambda item: _cwe_sort_key(item[0]))
    }
    meta_payload = {
        "schema_version": "diagvul.cwe_meta.v1",
        "cwe_version": version,
        "nodes": dict(sorted(metadata.items(), key=lambda item: _cwe_sort_key(item[0]))),
    }
    parse_summary = {
        "cwe_version": version,
        "xml_nodes": len(metadata),
        "usable_documents": len(documents),
        "graph_nodes": len(graph),
        "graph_edges": sum(len(value["children"]) for value in graph.values()),
        "kind_counts": dict(sorted(kind_counts.items())),
        "mapping_usage_counts": dict(sorted(mapping_counts.items())),
    }
    return documents, meta_payload, graph, parse_summary


def _load_retrieval_config(
    config_path: Path,
    model_catalog_path: Path,
) -> dict[str, Any]:
    if not config_path.is_file():
        raise FileNotFoundError(f"CWE retrieval config not found: {config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"CWE retrieval config must be a mapping: {config_path}")
    if not model_catalog_path.is_file():
        raise FileNotFoundError(f"Model catalog not found: {model_catalog_path}")
    catalog = yaml.safe_load(model_catalog_path.read_text(encoding="utf-8"))
    if not isinstance(catalog, dict) or not isinstance(catalog.get("models"), dict):
        raise ValueError(f"Model catalog requires a `models` mapping: {model_catalog_path}")
    models = catalog["models"]
    for section_name, expected_kind in (("embedding", "embedding"), ("reranker", "reranker")):
        section = raw.get(section_name)
        if not isinstance(section, dict):
            raise ValueError(f"CWE retrieval config requires a `{section_name}` mapping.")
        profile_name = str(section.get("profile") or "").strip()
        profile = models.get(profile_name)
        if not isinstance(profile, dict):
            raise ValueError(
                f"CWE retrieval {section_name}.profile references unknown model: "
                f"{profile_name!r}"
            )
        if str(profile.get("kind") or "").strip() != expected_kind:
            raise ValueError(f"models.{profile_name}.kind must be {expected_kind!r}.")
        resolved = {key: value for key, value in profile.items() if key != "kind"}
        resolved.update({key: value for key, value in section.items() if key != "profile"})
        resolved["profile"] = profile_name
        raw[section_name] = resolved
    unknown = sorted(
        set(raw)
        - {
            "method",
            "version",
            "view_id",
            "artifacts_dir",
            "xml_path",
            "query",
            "lexical",
            "embedding",
            "rrf",
            "graph",
            "reranker",
            "validator",
            "runtime",
            "service",
        }
    )
    if unknown:
        raise ValueError(f"Unknown CWE retrieval config keys: {unknown}")
    if str(raw.get("method") or "").strip() != "retrieval":
        raise ValueError("CWE retrieval config method must be 'retrieval'.")
    embedding = raw.get("embedding")
    if not isinstance(embedding, dict):
        raise ValueError("CWE retrieval config requires an `embedding` mapping.")
    embedding_unknown = sorted(
        set(embedding)
        - {
            "provider",
            "profile",
            "base_url",
            "model",
            "model_path",
            "dimensions",
            "normalize",
            "query_instruction",
            "top_k",
            "batch_size",
            "max_in_flight",
            "timeout",
            "max_retries",
            "retry_backoff_seconds",
            "service",
        }
    )
    if embedding_unknown:
        raise ValueError(f"Unknown embedding config keys: {embedding_unknown}")
    required = {
        "provider",
        "base_url",
        "model",
        "dimensions",
        "normalize",
        "query_instruction",
        "batch_size",
        "max_in_flight",
        "timeout",
        "max_retries",
    }
    missing = sorted(required - set(embedding))
    if missing:
        raise ValueError(f"Missing embedding config keys: {missing}")
    if str(embedding["provider"]) != "vllm":
        raise ValueError("CWE retrieval embedding.provider must be 'vllm'.")
    reranker = raw.get("reranker")
    if not isinstance(reranker, dict):
        raise ValueError("CWE retrieval config requires a `reranker` mapping.")
    reranker_unknown = sorted(
        set(reranker)
        - {
            "provider",
            "profile",
            "base_url",
            "model",
            "model_path",
            "hf_overrides",
            "instruction",
            "pool_k",
            "top_k",
            "batch_size",
            "max_in_flight",
            "timeout",
            "max_retries",
            "retry_backoff_seconds",
            "service",
        }
    )
    if reranker_unknown:
        raise ValueError(f"Unknown reranker config keys: {reranker_unknown}")
    missing = sorted(
        {
            "provider",
            "base_url",
            "model",
            "instruction",
            "pool_k",
            "top_k",
            "batch_size",
            "max_in_flight",
            "timeout",
            "max_retries",
        }
        - set(reranker)
    )
    if missing:
        raise ValueError(f"Missing reranker config keys: {missing}")
    if str(reranker["provider"]) != "vllm":
        raise ValueError("CWE retrieval reranker.provider must be 'vllm'.")
    for label, section, key in (
        ("embedding", embedding, "query_instruction"),
        ("reranker", reranker, "instruction"),
    ):
        instruction = str(section[key] or "").strip()
        if not instruction:
            raise ValueError(f"{label}.{key} must not be empty.")
        if "\n" in instruction or "\r" in instruction:
            raise ValueError(f"{label}.{key} must be one line.")
        section[key] = instruction
    hf_overrides = reranker.get("hf_overrides") or {}
    if hf_overrides and not isinstance(hf_overrides, dict):
        raise ValueError("reranker.hf_overrides must be a mapping.")
    classifier_tokens = hf_overrides.get("classifier_from_token")
    if classifier_tokens is not None:
        if (
            not isinstance(classifier_tokens, list)
            or not classifier_tokens
            or any(not isinstance(token, str) or not token.strip() for token in classifier_tokens)
        ):
            raise ValueError(
                "reranker.hf_overrides.classifier_from_token must be a non-empty "
                "list of strings."
            )
    for label, section in (("embedding", embedding), ("reranker", reranker)):
        if section.get("model_path"):
            expanded = os.path.expandvars(os.path.expanduser(str(section["model_path"])))
            if "$" in expanded:
                raise ValueError(f"Unresolved environment variable in {label}.model_path")
            model_path = Path(expanded)
            if not model_path.exists():
                raise FileNotFoundError(
                    f"{label.capitalize()} model path not found: {model_path}"
                )
            section["model_path"] = str(model_path)
        section["base_url"] = str(section["base_url"]).rstrip("/")
    return raw


def _write_bm25(documents: list[CweDocument], output_dir: Path) -> dict[str, Any]:
    tokenized = [tokenize(document.lexical_text) for document in documents]
    document_frequency: Counter[str] = Counter()
    for tokens in tokenized:
        document_frequency.update(set(tokens))
    document_count = len(documents)
    if not document_count:
        raise ValueError("Cannot build BM25 index without CWE documents.")
    idf = {
        term: math.log(1 + (document_count - frequency + 0.5) / (frequency + 0.5))
        for term, frequency in sorted(document_frequency.items())
    }
    payload = {
        "schema_version": "diagvul.cwe_bm25.v1",
        "k1": 1.5,
        "b": 0.75,
        "average_document_length": sum(map(len, tokenized)) / document_count,
        "ids": [document.cwe_id for document in documents],
        "documents": tokenized,
        "idf": idf,
    }
    bm25_dir = output_dir / BM25_DIRNAME
    bm25_dir.mkdir(parents=True, exist_ok=True)
    (bm25_dir / BM25_FILENAME).write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    return {"terms": len(idf), "average_document_length": payload["average_document_length"]}


def _encode_documents(
    documents: list[CweDocument],
    *,
    config: dict[str, Any],
    output_path: Path,
) -> dict[str, Any]:
    return asyncio.run(
        _encode_documents_vllm(
            documents,
            config=config,
            output_path=output_path,
        )
    )


async def _encode_documents_vllm(
    documents: list[CweDocument],
    *,
    config: dict[str, Any],
    output_path: Path,
) -> dict[str, Any]:
    embedding = config["embedding"]
    batch_size = int(embedding.get("batch_size", 32))
    if batch_size < 1:
        raise ValueError(f"embedding.batch_size must be >= 1, got {batch_size}")
    client = AsyncVllmClient(
        VllmClientConfig(
            base_url=str(embedding["base_url"]),
            model=str(embedding["model"]),
            timeout=float(embedding["timeout"]),
            max_retries=int(embedding["max_retries"]),
            retry_backoff_seconds=float(embedding.get("retry_backoff_seconds") or 0.5),
        )
    )
    try:
        models = await client.models()
        if str(embedding["model"]) not in models:
            raise ValueError(
                f"Embedding service model mismatch: expected {embedding['model']}, "
                f"available={models}."
            )
        vectors: list[np.ndarray] = []
        texts = [document.semantic_text for document in documents]
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = await client.embeddings(batch)
            vectors.append(encoded)
        matrix = np.vstack(vectors).astype(np.float32)
    finally:
        await client.aclose()
    if bool(embedding["normalize"]):
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("Embedding service returned a zero vector.")
        matrix = matrix / norms
    expected_dimensions = int(embedding["dimensions"])
    if matrix.ndim != 2 or matrix.shape != (len(documents), expected_dimensions):
        raise ValueError(
            "Embedding service returned invalid shape: "
            f"{matrix.shape}; expected ({len(documents)}, {expected_dimensions})"
        )
    np.savez_compressed(
        output_path,
        ids=np.asarray([document.cwe_id for document in documents]),
        vectors=matrix,
    )
    return {
        "provider": "vllm",
        "base_url": str(embedding["base_url"]),
        "model": str(embedding["model"]),
        "model_path": str(embedding.get("model_path") or ""),
        "rows": int(matrix.shape[0]),
        "dimensions": int(matrix.shape[1]),
        "normalized": bool(embedding["normalize"]),
        "batch_size": batch_size,
    }


def build_cwe_index(
    *,
    xml_path: Path,
    output_dir: Path,
    config_path: Path,
    model_catalog_path: Path,
) -> dict[str, Any]:
    config = _load_retrieval_config(config_path, model_catalog_path)
    documents, metadata, graph, summary = _parse_catalog(xml_path)
    temp_dir = output_dir.parent / f".{output_dir.name}.building"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir(parents=True)
    try:
        with (temp_dir / TEXT_FILENAME).open("w", encoding="utf-8") as handle:
            for document in documents:
                handle.write(json.dumps(document.to_dict(), ensure_ascii=False) + "\n")
        (temp_dir / META_FILENAME).write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (temp_dir / GRAPH_FILENAME).write_text(
            json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        summary["bm25"] = _write_bm25(documents, temp_dir)
        summary["semantic_embeddings"] = _encode_documents(
            documents,
            config=config,
            output_path=temp_dir / EMBEDDING_FILENAME,
        )
        summary["retrieval_config"] = config
        summary["source_xml"] = str(xml_path.resolve())
        summary["schema_version"] = "diagvul.cwe_retrieval_build.v1"
        (temp_dir / SUMMARY_FILENAME).write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        check_cwe_index(temp_dir)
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
        raise ValueError(f"Invalid JSON artifact {path}: {exc}") from exc


def _load_documents(path: Path) -> list[dict[str, Any]]:
    documents: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected object at {path}:{line_number}")
            documents.append(value)
    return documents


def check_cwe_index(artifacts_dir: Path) -> dict[str, Any]:
    missing = [name for name in REQUIRED_ARTIFACTS if not (artifacts_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing CWE retrieval artifacts in {artifacts_dir}: {missing}")
    documents = _load_documents(artifacts_dir / TEXT_FILENAME)
    metadata = _load_json(artifacts_dir / META_FILENAME)
    graph = _load_json(artifacts_dir / GRAPH_FILENAME)
    bm25 = _load_json(artifacts_dir / BM25_DIRNAME / BM25_FILENAME)
    if not isinstance(metadata, dict) or not isinstance(metadata.get("nodes"), dict):
        raise ValueError(f"{META_FILENAME} must contain a `nodes` mapping.")
    nodes = metadata["nodes"]
    ids = [str(document.get("cwe_id") or "") for document in documents]
    if not ids or any(not cwe_id for cwe_id in ids):
        raise ValueError(f"{TEXT_FILENAME} contains empty CWE ids.")
    if len(ids) != len(set(ids)):
        raise ValueError(f"{TEXT_FILENAME} contains duplicate CWE ids.")
    invalid = [cwe_id for cwe_id in ids if not (nodes.get(cwe_id) or {}).get("usable_for_label")]
    if invalid:
        raise ValueError(f"Unusable CWE nodes entered {TEXT_FILENAME}: {invalid[:10]}")
    if bm25.get("ids") != ids or len(bm25.get("documents") or []) != len(ids):
        raise ValueError("BM25 rows or ids do not match cwe_text.jsonl.")
    if not isinstance(graph, dict):
        raise ValueError(f"{GRAPH_FILENAME} must be a mapping.")
    for cwe_id, edges in graph.items():
        if cwe_id not in nodes:
            raise ValueError(f"Graph contains unknown node: {cwe_id}")
        for related_id in [*(edges.get("parents") or []), *(edges.get("children") or [])]:
            if related_id not in nodes:
                raise ValueError(f"Graph edge references unknown node: {cwe_id}->{related_id}")
        for parent_id in edges.get("parents") or []:
            if cwe_id not in (graph.get(parent_id) or {}).get("children", []):
                raise ValueError(f"Graph edge is not bidirectional: {parent_id}->{cwe_id}")
        for child_id in edges.get("children") or []:
            if cwe_id not in (graph.get(child_id) or {}).get("parents", []):
                raise ValueError(f"Graph edge is not bidirectional: {cwe_id}->{child_id}")
    with np.load(artifacts_dir / EMBEDDING_FILENAME, allow_pickle=False) as embeddings:
        embedding_ids = embeddings["ids"].astype(str).tolist()
        vectors = embeddings["vectors"]
    if embedding_ids != ids:
        raise ValueError("Semantic embedding ids do not match cwe_text.jsonl.")
    if vectors.ndim != 2 or vectors.shape[0] != len(ids):
        raise ValueError("Semantic embedding rows do not match cwe_text.jsonl.")
    return {
        "ok": True,
        "artifacts_dir": str(artifacts_dir),
        "documents": len(ids),
        "metadata_nodes": len(nodes),
        "graph_nodes": len(graph),
        "embedding_dimensions": int(vectors.shape[1]),
    }
