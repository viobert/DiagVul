"""Build the six-column DiagVul package without changing its source artifacts.

Run with ``python -m diagvul.annotate.publication --help``. Source lineage and
annotation edits belong in a separate private audit directory, never the package.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

from diagvul.common.io import require_new_outputs, _install_no_replace

import pyarrow as pa
import pyarrow.parquet as pq
import datasets
from datasets import Features, Value, load_from_disk

from diagvul.annotate.runs.exports import (
    _validate_accepted_nonvulnerability_info,
    _validate_accepted_vulnerability_info,
    _validate_nonvulnerability_info,
    _validate_vulnerability_info,
    info_nonvul_feature,
    info_vul_feature,
)
from diagvul.clean.formatting import lex_tokens, map_lines, strip_comments_for_format, token_lines

COLUMNS = ["id", "project", "code", "label", "info_vul", "info_nonvul"]
SPLITS = ("train", "validation", "test", "test-fresh")
LINE_REFERENCE = re.compile(
    r"\b[Ll]ines?\s+\d+(?:\s*[-–]\s*\d+)?"
    r"(?:(?:\s*,\s*(?:and\s+)?|\s+(?:and|or)\s+)\d+(?:\s*[-–]\s*\d+)?)*"
)
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002fa1f]")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text())


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)


def line_numbers(item: dict) -> set[int]:
    result = set()
    for key in ("primary_lines", "supporting_lines", "operation_lines", "protection_lines"):
        result.update(item.get(key, []))
    result.update(entry["line"] for entry in item.get("line_localization", []))
    return result


def evidence(code: str, numbers) -> list[dict]:
    lines = code.splitlines()
    return [{"line": n, "text": lines[n - 1] if 1 <= n <= len(lines) else None} for n in sorted(set(numbers))]


def display_lines(numbers: list[int]) -> str:
    groups = []
    for n in numbers:
        if groups and groups[-1][-1] + 1 == n:
            groups[-1].append(n)
        else:
            groups.append([n])
    parts = [str(g[0]) if len(g) == 1 else f"{g[0]}-{g[-1]}" for g in groups]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def remap_prose(value, resolve: Callable[[int], list[int]]):
    """Translate explicit English line references, failing on unmappable phrases.

    A range may contain removed whitespace/comments; it must retain actual code.
    Caller-supplied evidence corrections must handle comment-only references.
    """
    if isinstance(value, str):
        def replace(match):
            parts = re.findall(r"(\d+)(?:\s*[-–]\s*(\d+))?", match[0])
            old = []
            for start, end in parts:
                require(int(end or start) >= int(start), f"Reversed line range: {match[0]}")
                old.extend(range(int(start), int(end or start) + 1))
            new = sorted({mapped for number in old for mapped in resolve(number)})
            require(bool(new), f"Unmappable text reference: {match[0]}")
            if new == sorted(set(old)):
                return match[0]
            prefix = "Line" if match[0][0].isupper() else "line"
            return prefix + ("s" if len(new) > 1 else "") + " " + display_lines(new)
        return LINE_REFERENCE.sub(replace, value)
    if isinstance(value, list):
        return [remap_prose(item, resolve) for item in value]
    if isinstance(value, dict):
        return {key: remap_prose(item, resolve) for key, item in value.items()}
    return value


def remap_issue(item: dict, resolve: Callable[[int], list[int]], *, prose: bool = True) -> dict:
    result = remap_prose(item, resolve) if prose else copy.deepcopy(item)
    for key in ("primary_lines", "supporting_lines"):
        result[key] = sorted({m for n in item[key] for m in resolve(n)})
    merged = defaultdict(list)
    for entry in result["line_localization"]:
        mapped = resolve(entry["line"])
        require(bool(mapped), f"Unmappable localization: {entry}")
        for n in mapped:
            reasons = merged[n, entry["role"]]
            if entry["reason"] not in reasons:
                reasons.append(entry["reason"])
    result["line_localization"] = [
        {"line": n, "role": role, "reason": " | ".join(reasons)}
        for (n, role), reasons in sorted(merged.items())
    ]
    return result


class TokenLineMap:
    def __init__(self, original: str, cleaned: str):
        self.original = original
        self.stripped = strip_comments_for_format(original)
        self.before, before_errors = lex_tokens(self.stripped.text)
        self.after, after_errors = lex_tokens(cleaned)
        raw, raw_errors = lex_tokens(original)
        require(not (self.stripped.issues or before_errors or after_errors or raw_errors), "Lexer failed")
        require([t.text for t in self.before] == [t.text for t in self.after], "Code token drift")
        self.raw_lines = token_lines(raw)
        self.cache: dict[int, list[int]] = {}
        self.omitted: dict[int, dict] = {}

    def __call__(self, number: int) -> list[int]:
        require(type(number) is int and 1 <= number <= len(self.original.splitlines()), f"Invalid source line {number}")
        if number not in self.cache:
            result = map_lines([number], self.before, self.after, self.stripped.output_to_original_line, self.raw_lines)
            require(not result["unmapped_code_lines"], f"Unmapped source tokens on line {number}")
            self.cache[number] = result["mapped_lines"]
            if not result["mapped_lines"]:
                self.omitted[number] = result
        return self.cache[number]

    def required(self, number: int) -> list[int]:
        result = self(number)
        require(bool(result), f"Annotation refers only to removed comment/whitespace: {number}")
        return result


def public_features() -> Features:
    return Features({
        "id": Value("int64"), "project": Value("string"), "code": Value("string"),
        "label": Value("bool"), "info_vul": info_vul_feature(), "info_nonvul": info_nonvul_feature(),
    })


def validate_row(row: dict, expected_id: int, *, private_markers: list[str]) -> None:
    require(list(row) == COLUMNS, "Unexpected public columns")
    require(type(row["id"]) is int and row["id"] == expected_id, "Nonsequential split ID")
    require(type(row["label"]) is bool, "Label must be boolean")
    require(isinstance(row["code"], str) and bool(row["code"].strip()), "Missing source code")
    require(row["project"] is None or (isinstance(row["project"], str) and bool(row["project"].strip())), "Invalid project")
    require(isinstance(row["info_vul"], list) and isinstance(row["info_nonvul"], list), "Invalid annotations")
    require(bool(row["info_vul"]) == row["label"] and bool(row["info_nonvul"]) != row["label"], "Label/annotation mismatch")
    _validate_vulnerability_info(row["info_vul"])
    _validate_nonvulnerability_info(row["info_nonvul"])
    _validate_accepted_vulnerability_info(row["info_vul"])
    _validate_accepted_nonvulnerability_info(row["info_nonvul"])
    code_lines = row["code"].splitlines()
    for item in row["info_vul"] + row["info_nonvul"]:
        for number in line_numbers(item):
            require(type(number) is int and 1 <= number <= len(code_lines), f"Out-of-bounds line {number}")
            require(bool(code_lines[number - 1].strip()), f"Blank annotation line {number}")
        for text in strings(item):
            require(not HAN.search(text), "Non-English annotation text")
    for text in strings(row):
        require(not any(marker.casefold() in text.casefold() for marker in private_markers), "Private identity marker in public data")


def verify_manifest(root: Path, entries: dict) -> None:
    for relative, record in entries.items():
        entry = Path(relative)
        require(not entry.is_absolute() and ".." not in entry.parts, "Unsafe manifest path")
        path = root / entry
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root.resolve()), "Manifest path escapes source root")
        expected = record if isinstance(record, str) else record["sha256"]
        require(sha_file(path) == expected, f"Input checksum mismatch: {relative}")


def require_dataset_manifest(root: Path, relative: str, splits: tuple[str, ...], entries: dict) -> None:
    """Every file used by load_from_disk must belong to the pinned manifest."""
    prefix = Path(relative)
    def bound(name: Path):
        require(name.as_posix() in entries, f"Dataset file missing from manifest: {name}")
        return root / name
    descriptor = read_json(bound(prefix / "dataset_dict.json"))
    require(set(descriptor["splits"]) == set(splits), "Unexpected dataset splits")
    for split in splits:
        state = read_json(bound(prefix / split / "state.json"))
        bound(prefix / split / "dataset_info.json")
        for item in state["_data_files"] + state.get("_indices_data_files", []):
            filename = item["filename"]
            require(isinstance(filename, str) and Path(filename).name == filename,
                    "Unsafe dataset shard path")
            bound(prefix / split / filename)


def publication_policy(config: dict) -> dict:
    """Require version-specific counts and local privacy rules; never infer them."""
    require(config.get("schema_version") == "diagvul.publication-contract.v1", "Unsupported publication contract")
    policy = config.get("publication")
    fields = {"expected_splits", "expected_missing_projects", "private_markers",
              "remove_blank_line_members", "missing_project_to_null", "readme_sha256"}
    require(isinstance(policy, dict) and set(policy) == fields, "Incomplete publication policy")
    counts = policy["expected_splits"]
    require(isinstance(counts, dict) and set(counts) == set(SPLITS), "All four split counts are required")
    for split, pair in counts.items():
        require(isinstance(pair, list) and len(pair) == 2 and
                all(type(n) is int for n in pair) and 0 <= pair[1] <= pair[0],
                f"Invalid row/vulnerability counts: {split}")
    missing = policy["expected_missing_projects"]
    require(type(missing) is int and missing >= 0, "Missing-project count must be explicit")
    markers = policy["private_markers"]
    require(isinstance(markers, list) and bool(markers) and
            all(isinstance(x, str) and bool(x.strip()) for x in markers),
            "Explicit nonempty local privacy markers are required")
    for field in ("remove_blank_line_members", "missing_project_to_null"):
        require(type(policy[field]) is bool, f"Explicit boolean policy required: {field}")
    require(isinstance(policy["readme_sha256"], str) and
            re.fullmatch(r"[0-9a-f]{64}", policy["readme_sha256"]) is not None,
            "An explicit public README hash is required")
    require(isinstance(config.get("patches"), list), "Explicit reviewed corrections list required")
    return policy


def build(args) -> dict:
    output, audit = args.output.absolute(), args.audit.absolute()
    stage = output.with_name(output.name + ".staging")
    require_new_outputs(output, audit, stage,
                        input_paths=[args.mainline, args.fresh, args.fresh_source,
                                     args.contract, args.readme])
    require(sha_file(args.contract) == args.contract_sha256, "Publication contract checksum mismatch")
    config = read_json(args.contract)
    policy = publication_policy(config)
    private_markers = policy["private_markers"]
    require(sha_file(args.readme) == policy["readme_sha256"], "README checksum mismatch")
    source_roots = {"mainline": args.mainline, "fresh": args.fresh, "fresh_source": args.fresh_source}
    require(set(config["inputs"]) == set(source_roots), "All three explicit source contracts are required")
    manifest_names = {"mainline": "release_manifest.json", "fresh": "artifact_manifest.json",
                      "fresh_source": "selection_summary.json"}
    for name, spec in config["inputs"].items():
        require(spec["manifest"] == manifest_names[name], f"Unexpected input manifest: {name}")
        verify_manifest(source_roots[name], {spec["manifest"]: spec["sha256"]})
    main_files = read_json(args.mainline / "release_manifest.json")["files"]
    fresh_files = read_json(args.fresh / "artifact_manifest.json")["files"]
    verify_manifest(args.mainline, main_files)
    verify_manifest(args.fresh, fresh_files)
    require_dataset_manifest(args.mainline, ".", ("train", "valid", "test"), main_files)
    require_dataset_manifest(args.fresh, "structured/dataset", ("test",), fresh_files)
    require("lineage_mapping.jsonl" in fresh_files, "Fresh lineage missing from manifest")
    selection_hashes = read_json(args.fresh_source / "selection_summary.json")["output_sha256"]
    verify_manifest(args.fresh_source, {name: selection_hashes[name] for name in ("source_records.jsonl", "normalized_records.jsonl")})
    main = load_from_disk(str(args.mainline))
    fresh = load_from_disk(str(args.fresh / "structured/dataset"))["test"]
    lineage = read_jsonl(args.fresh / "lineage_mapping.jsonl")
    source_rows = read_jsonl(args.fresh_source / "source_records.jsonl")
    normalized_rows = read_jsonl(args.fresh_source / "normalized_records.jsonl")
    sources = {r["id"]: r for r in source_rows}
    normalized = {r["id"]: r for r in normalized_rows}
    require(len(sources) == len(source_rows) and len(normalized) == len(normalized_rows), "Duplicate fresh source ID")
    require(len(fresh) == len(lineage), "Fresh lineage length mismatch")
    patches = defaultdict(list)
    for index, patch in enumerate(config["patches"]):
        patches[patch["origin"], patch["input_split"], patch["input_id"]].append((index, patch))
    used_patches = set()
    audit.mkdir(parents=True, exist_ok=False)
    stage.mkdir(parents=True, exist_ok=False)
    changes = (audit / "annotation_changes.jsonl").open("w")
    ids = (audit / "id_mapping.jsonl").open("w")
    mappings = (audit / "fresh_line_mapping.jsonl").open("w")
    change_counts = Counter()
    changed_rows = set()
    features = public_features()
    seen_codes: dict[str, str] = {}
    stats = {}

    def record_change(split, public_id, source_id, kind, path, before, after, old_code, new_code, reason, old_numbers=(), new_numbers=(), origin="mainline"):
        require(before != after, "Empty change record")
        changes.write(json.dumps({
            "split": split, "id": public_id, "input_id": source_id, "origin": origin,
            "kind": kind, "path": path, "before": before, "after": after,
            "reason": reason, "old_code_sha256": sha_bytes(old_code.encode()),
            "code_sha256": sha_bytes(new_code.encode()),
            "old_line_evidence": evidence(old_code, old_numbers),
            "new_line_evidence": evidence(new_code, new_numbers),
        }, ensure_ascii=False) + "\n")
        change_counts[kind] += 1
        changed_rows.add((split, public_id))

    def apply_patches(row, origin, input_split, split, public_id):
        for index, patch in patches[origin, input_split, row["id"]]:
            require(sha_bytes(row["code"].encode()) == patch["code_sha256"], "Correction code hash mismatch")
            parent = row
            for part in patch["path"][:-1]:
                parent = parent[part]
            key = patch["path"][-1]
            require(parent[key] == patch["before"], f"Correction no longer applies: {index}")
            record_change(split, public_id, row["id"], patch["kind"], patch["path"], parent[key], patch["after"], row["code"], row["code"], patch["reason"], patch["evidence_lines"], patch["evidence_lines"], origin=origin)
            parent[key] = copy.deepcopy(patch["after"])
            used_patches.add(index)

    try:
        for split, dataset in [("train", main["train"]), ("validation", main["valid"]), ("test", main["test"]), ("test-fresh", fresh)]:
            input_split = "valid" if split == "validation" else split
            count = vul = missing_projects = 0
            digest = hashlib.sha256()
            batch = []
            path = stage / f"{split}.parquet"
            with pq.ParquetWriter(path, features.arrow_schema, compression="zstd") as writer:
                for public_id, original in enumerate(dataset, 1):
                    row = copy.deepcopy(original)
                    if split == "test-fresh":
                        link = lineage[public_id - 1]
                        require(link["dataset_index"] == public_id - 1 and link["id"] == row["id"] and link["source_id"] == row["source_id"], "Fresh row/lineage mismatch")
                        source = copy.deepcopy(sources[link["original_id"]])
                        norm = normalized[link["normalized_selection_id"]]
                        require(source["source_id"] == link["original_source_id"] and norm["source_id"] == link["clean_source_id"], "Fresh source ID mismatch")
                        require(row["code"] == norm["code"] and row["label"] == source["label"] == norm["label"] == link["label"], "Fresh code/label mismatch")
                        require(source["project"] == norm["project"] == link["project"], "Fresh project mismatch")
                        require(sha_bytes(source["code"].encode()) == link["original_code_sha256"] and sha_bytes(row["code"].encode()) == link["code_sha256"], "Fresh code hash mismatch")
                        apply_patches(source, "fresh_source", "test-fresh", split, public_id)
                        mapper = TokenLineMap(source["code"], row["code"])
                        if row["label"]:
                            structural = [remap_issue(item, mapper.required, prose=False) for item in source["info_vul"]]
                            require(structural == row["info_vul"], "Frozen fresh vulnerability annotations differ from verified reconstruction")
                            mapped = [remap_prose(item, mapper) for item in structural]
                            # The structure already uses cleaned coordinates; only prose is translated here.
                            row["info_vul"] = mapped
                            row["info_nonvul"] = []
                            field = "info_vul"
                        else:
                            mapped = []
                            for item in source["info_nonvul"]:
                                new_item = remap_prose(item, mapper)
                                for key in ("operation_lines", "protection_lines"):
                                    new_item[key] = sorted({m for n in item[key] for m in mapper.required(n)})
                                mapped.append(new_item)
                            row["info_nonvul"] = mapped
                            require(not row["info_vul"], "Non-vulnerable fresh row has vulnerability annotations")
                            field = "info_nonvul"
                        before = source[field]
                        if before != row[field]:
                            record_change(split, public_id, source["id"], "fresh_token_line_mapping", [field], before, row[field], source["code"], row["code"], "Exact token-position mapping from the reviewed source to the frozen cleaned code, including explicit prose references.", {n for item in before for n in line_numbers(item)}, {n for item in row[field] for n in line_numbers(item)}, origin="fresh_source")
                        row["project"] = source["project"]
                        mappings.write(json.dumps({"id": public_id, "input_id": original["id"], "original_id": source["id"], "original_code_sha256": link["original_code_sha256"], "code_sha256": link["code_sha256"], "line_map": mapper.cache, "comments_or_whitespace_inside_prose_ranges": mapper.omitted}) + "\n")
                    else:
                        apply_patches(row, "mainline", input_split, split, public_id)
                        code_lines = row["code"].splitlines()
                        for index, item in enumerate(row["info_nonvul"]):
                            for key in ("operation_lines", "protection_lines"):
                                old = item[key]
                                require(all(1 <= n <= len(code_lines) for n in old), "Unreviewed out-of-bounds reference")
                                new = [n for n in old if code_lines[n - 1].strip()]
                                require(bool(new), "Unreviewed all-blank annotation")
                                if new != old:
                                    require(policy["remove_blank_line_members"], "Blank-line cleanup was not explicitly enabled")
                                    record_change(split, public_id, row["id"], "remove_blank_line_members", ["info_nonvul", index, key], old, new, row["code"], row["code"], "Remove whitespace-only members from an evidence set that retains explicit nonblank code references.", old, new)
                                    item[key] = new
                    project = row["project"]
                    if project is None or (isinstance(project, str) and not project.strip()):
                        require(policy["missing_project_to_null"], "Missing-project conversion was not explicitly enabled")
                        if project is not None:
                            record_change(split, public_id, row["id"], "missing_project_to_null", ["project"], project, None, row["code"], row["code"], "The user explicitly permits null for missing repository names; no project is inferred.")
                        project = None
                        missing_projects += 1
                    public = {"id": public_id, "project": project, "code": row["code"], "label": row["label"], "info_vul": row["info_vul"], "info_nonvul": row["info_nonvul"]}
                    require(public["code"] == original["code"] and public["label"] == original["label"], "Code or label changed")
                    try:
                        validate_row(public, public_id, private_markers=private_markers)
                    except ValueError as exc:
                        raise ValueError(f"{split} input ID {original['id']}: {exc}") from exc
                    code_hash = sha_bytes(public["code"].encode())
                    require(code_hash not in seen_codes or seen_codes[code_hash] == split, "Exact code overlap across splits")
                    seen_codes[code_hash] = split
                    id_record = {"split": split, "id": public_id, "input_split": input_split, "input_id": original["id"], "source_id": original["source_id"], "code_sha256": code_hash}
                    if split == "test-fresh":
                        id_record["source_lineage"] = link
                    ids.write(json.dumps(id_record, ensure_ascii=False) + "\n")
                    digest.update(canonical(public) + b"\n")
                    batch.append(public)
                    count += 1
                    vul += int(public["label"])
                    if len(batch) == 512:
                        writer.write_table(pa.Table.from_pylist(batch, schema=features.arrow_schema))
                        batch.clear()
                if batch:
                    writer.write_table(pa.Table.from_pylist(batch, schema=features.arrow_schema))
            require((count, vul) == tuple(policy["expected_splits"][split]), f"Unexpected split counts: {split}")
            observed = hashlib.sha256()
            reloaded_count = 0
            parquet = pq.ParquetFile(path)
            require(parquet.schema_arrow == features.arrow_schema, "Parquet schema changed")
            for loaded_batch in parquet.iter_batches(batch_size=512):
                for loaded in loaded_batch.to_pylist():
                    reloaded_count += 1
                    validate_row(loaded, reloaded_count, private_markers=private_markers)
                    observed.update(canonical(loaded) + b"\n")
            require(reloaded_count == count and observed.digest() == digest.digest(), "Parquet roundtrip mismatch")
            stats[split] = {"file": path.name, "rows": count, "vul": vul, "nonvul": count - vul, "missing_project": missing_projects, "sha256": sha_file(path), "bytes": path.stat().st_size}
            print(json.dumps({"split": split, **stats[split]}), flush=True)
        require(used_patches == set(range(len(config["patches"]))), f"Unused corrections: {set(range(len(config['patches']))) - used_patches}")
        require(sum(s["missing_project"] for s in stats.values()) == policy["expected_missing_projects"], "Missing-project count changed")
    finally:
        changes.close()
        ids.close()
        mappings.close()

    metadata = {
        "name": "DiagVul", "format": "Apache Parquet", "columns": COLUMNS,
        "id_policy": "IDs restart at 1 in each file; identify a sample using (split, id).",
        "line_policy": "All structured line numbers are 1-based relative to code.splitlines(), including blank lines in the count.",
        "license": None, "license_status": "Not yet selected; redistribution terms require review before publication.",
        "splits": stats,
    }
    write_json(stage / "dataset.json", metadata)
    write_json(stage / "schema.json", features.to_dict())
    readme = args.readme.read_text()
    (stage / "README.md").write_text(readme)
    for file in stage.iterdir():
        if file.suffix in (".json", ".md"):
            require(not HAN.search(file.read_text()) and not any(marker.casefold() in file.read_text().casefold() for marker in private_markers), "Nonpublic metadata")
    (stage / "SHA256SUMS").write_text("".join(f"{sha_file(p)}  {p.name}\n" for p in sorted(stage.iterdir()) if p.is_file()))
    provenance = audit / "provenance"
    provenance.mkdir()
    module_root = Path(__file__).resolve().parents[1]
    for relative in ("annotate/publication.py", "annotate/runs/exports.py", "clean/formatting.py"):
        target = provenance / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((module_root / relative).read_bytes())
    (provenance / "public_README.md").write_bytes(args.readme.read_bytes())
    write_json(provenance / "arguments.json", {
        key: str(value.resolve()) if isinstance(value, Path) else value
        for key, value in vars(args).items()})
    write_json(audit / "applied_corrections.json", config)
    summary = {
        "status": "validated_local_package_not_published", "dataset_name": "DiagVul",
        "public_directory": str(output), "columns": COLUMNS, "splits": stats,
        "rows": sum(s["rows"] for s in stats.values()), "vul": sum(s["vul"] for s in stats.values()),
        "annotation_or_metadata_changed_rows": len(changed_rows), "change_events": dict(change_counts),
        "explicit_correction_count": len(used_patches), "fresh_nonvul_restored": stats["test-fresh"]["nonvul"],
        "source_code_and_labels_unchanged": True, "exact_code_overlap_between_splits": 0,
        "structured_annotation_blank_lines": 0, "structured_annotation_out_of_bounds": 0,
        "review_scope": "Targeted line-coordinate repair, whitespace-reference cleanup, and recovery of existing fresh annotations; not a complete semantic relabeling or human blind audit.",
        "schema_changes": {"removed": ["source_id", "source_split", "split", "fixed_code"], "id": "1-based within each output file", "missing_project": "null, explicitly authorized"},
        "inputs": {key: {"root": str(source_roots[key].resolve()), **spec} for key, spec in config["inputs"].items()},
        "contract_sha256": sha_file(args.contract),
        "runtime": {"python": sys.version, "datasets": datasets.__version__, "pyarrow": pa.__version__},
        "files": {p.name: sha_file(p) for p in sorted(stage.iterdir())},
        "private_files": {str(p.relative_to(audit)): sha_file(p) for p in sorted(audit.rglob("*")) if p.is_file()},
    }
    write_json(audit / "summary.json", summary)
    require(sha_file(args.contract) == args.contract_sha256, "Contract changed during export")
    require(sha_file(args.readme) == policy["readme_sha256"], "README changed during export")
    for name, spec in config["inputs"].items():
        verify_manifest(source_roots[name], {spec["manifest"]: spec["sha256"]})
    verify_manifest(args.mainline, read_json(args.mainline / "release_manifest.json")["files"])
    verify_manifest(args.fresh, read_json(args.fresh / "artifact_manifest.json")["files"])
    verify_manifest(args.fresh_source, {name: selection_hashes[name] for name in ("source_records.jsonl", "normalized_records.jsonl")})
    _install_no_replace(stage, output)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("mainline", "fresh", "fresh-source", "contract", "readme", "output", "audit"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--contract-sha256", required=True)
    args = parser.parse_args()
    result = build(args)
    print(json.dumps({"rows": result["rows"], "changes": result["change_events"], "output": result["public_directory"]}, indent=2))


if __name__ == "__main__":
    main()
