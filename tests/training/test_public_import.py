from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import load_from_disk

from diagvul.annotate.publication import COLUMNS, SPLITS, public_features
from diagvul.training import recipes as r
from diagvul.training.public_import import import_public


def public_row(split: str, sample_id: int, *, project: str | None) -> dict:
    label = sample_id == 1
    issue = {"issue_id": "ISSUE-1", "primary_lines": [1], "supporting_lines": [],
             "cwe_id": ["CWE-787"], "cwe_evidence_summary": "The destination has no bounds guard.",
             "cwe_rejected_alternatives": [],
             "line_localization": [{"line": 1, "role": "root_cause", "reason": "Unchecked write."}],
             "reason_summary": "An index can exceed the destination bound.", "fix_reason_summary": "Check the bound.",
             "keywords": ["bounds", "write", "unchecked index"]}
    safe = {"operation_lines": [1], "protection_lines": [1], "risk_surface": "memory_bounds",
            "danger_point": "Copying bytes.", "safety_basis": "Capacity is checked before copying.",
            "reason_summary": "The operation is guarded."}
    return {"id": sample_id, "project": project,
            "code": f"int {split.replace('-', '_')}_{sample_id}(int x) {{ return x; }}",
            "label": label, "info_vul": [issue] if label else [], "info_nonvul": [] if label else [safe]}


def seal(package: Path) -> str:
    (package / "SHA256SUMS").write_text("".join(
        f"{r.sha256(path)}  {path.name}\n" for path in sorted(package.iterdir()) if path.name != "SHA256SUMS"))
    return r.sha256(package / "SHA256SUMS")


def package_at(tmp_path: Path, *, missing: bool = False) -> tuple[Path, str, dict]:
    package = tmp_path / "public"; package.mkdir()
    features = public_features()
    rows, stats = {}, {}
    for split in SPLITS:
        rows[split] = [public_row(split, i, project=None if missing and i == 1 else "fixture") for i in (1, 2)]
        path = package / f"{split}.parquet"
        pq.write_table(pa.Table.from_pylist(rows[split], schema=features.arrow_schema), path)
        stats[split] = {"file": path.name, "rows": 2, "vul": 1, "nonvul": 1,
                        "missing_project": int(missing), "sha256": r.sha256(path), "bytes": path.stat().st_size}
    r.write_json(package / "dataset.json", {"name": "DiagVul", "format": "Apache Parquet", "columns": COLUMNS,
                                           "splits": stats, "license": None})
    r.write_json(package / "schema.json", features.to_dict())
    (package / "README.md").write_text("Synthetic public package for offline tests.\n")
    return package, seal(package), rows


def test_public_import_preserves_targets_and_prepares_all_three_recipes(tmp_path: Path) -> None:
    package, digest, original = package_at(tmp_path, missing=True)
    before = {path.name: path.read_bytes() for path in package.iterdir()}
    result = import_public(package=package, checksums_sha256=digest, output_root=tmp_path / "imported",
                           missing_project="empty-string")
    data = load_from_disk(result["dataset_path"])
    assert set(data) == {"train", "valid", "test", "test-fresh"}
    for split, internal in (("train", "train"), ("validation", "valid"), ("test", "test"), ("test-fresh", "test-fresh")):
        for row, source in zip(data[internal], original[split], strict=True):
            assert {key: row[key] for key in COLUMNS if key != "project"} == {
                key: source[key] for key in COLUMNS if key != "project"}
            assert row["project"] == (source["project"] or "")
            assert row["publication_project_was_null"] == (source["project"] is None)
            assert row["source_split"] == split and row["split"] == internal
            assert row["source_id"] == f"publication:sha256:{digest}/{split}/{row['id']}"
    provenance = json.loads((Path(result["dataset_path"]) / "publication.json").read_bytes())
    assert provenance["identity_scope"] == "published_rows_only"
    assert result["null_to_empty_counts"] == {split: 1 for split in SPLITS}
    assert {path.name: path.read_bytes() for path in package.iterdir()} == before
    system = tmp_path / "system.txt"; system.write_text("Analyze the supplied function.\n")
    user = tmp_path / "user.txt"
    for recipe in ("rich", "schema", "binary"):
        user.write_text("{code}\n" if recipe == "binary" else "{line_numbered_code}\n")
        extra = {}
        if recipe == "binary":
            import yaml
            inference = tmp_path / "inference.yaml"
            inference.write_text(yaml.safe_dump([{"role": "system", "content": system.read_text()[:-1]},
                                                {"role": "user", "content": "{{code}}"}]))
            extra = {"inference_prompt": inference, "inference_prompt_sha256": r.sha256(inference)}
        output = tmp_path / recipe
        prepared = r.prepare_recipe(dataset_path=Path(result["dataset_path"]), source_manifest=Path(result["source_manifest"]),
            source_manifest_sha256=result["source_manifest_sha256"], split="train", recipe=recipe,
            system_prompt=system, system_prompt_sha256=r.sha256(system), user_prompt=user,
            user_prompt_sha256=r.sha256(user), output_dir=output, **extra)
        assert prepared["rows"] == 2
        assert r.validate_recipe_manifest(output / "manifest.json")["status"] == "completed"
        lineage = [json.loads(line) for line in (output / "lineage.jsonl").read_text().splitlines()]
        assert lineage[0]["source_id"].startswith("publication:sha256:") and lineage[0]["project"] == ""
    for split in ("test", "test-fresh"):
        with pytest.raises(r.ContractError, match="non-test"):
            r.prepare_recipe(dataset_path=Path(result["dataset_path"]), source_manifest=Path(result["source_manifest"]),
                source_manifest_sha256=result["source_manifest_sha256"], split=split, recipe="rich",
                system_prompt=system, system_prompt_sha256=r.sha256(system), user_prompt=user,
                user_prompt_sha256=r.sha256(user), output_dir=tmp_path / f"forbidden-{split}")
        assert not (tmp_path / f"forbidden-{split}").exists()


def test_missing_project_requires_explicit_flag_before_any_output(tmp_path: Path) -> None:
    package, digest, _ = package_at(tmp_path, missing=True)
    output = tmp_path / "must-not-exist"
    with pytest.raises(r.ContractError, match="explicitly select"):
        import_public(package=package, checksums_sha256=digest, output_root=output)
    assert not output.exists()


@pytest.mark.parametrize("mutation", ["sha", "count", "extra", "escape", "schema"])
def test_public_package_drift_and_unsafe_inventory_are_rejected(tmp_path: Path, mutation: str) -> None:
    package, digest, _ = package_at(tmp_path)
    if mutation == "sha":
        (package / "README.md").write_text("Changed after the checksum was frozen.")
    elif mutation == "count":
        path = package / "dataset.json"; meta = json.loads(path.read_bytes())
        meta["splits"]["train"]["rows"] = 3; path.write_text(json.dumps(meta)); digest = seal(package)
    elif mutation == "extra":
        (package / "undeclared.txt").write_text("Unexpected file")
    elif mutation == "escape":
        path = package / "SHA256SUMS"; path.write_text(f"{'a' * 64}  ../outside\n"); digest = r.sha256(path)
    else:
        (package / "schema.json").write_text('{}'); digest = seal(package)
    output = tmp_path / "must-not-exist"
    with pytest.raises((r.ContractError, ValueError)):
        import_public(package=package, checksums_sha256=digest, output_root=output)
    assert not output.exists()


def test_public_cli_requires_no_private_ledger_and_never_overwrites(tmp_path: Path) -> None:
    package, digest, _ = package_at(tmp_path)
    output = tmp_path / "imported"
    assert r.main(["import-public", "--package", str(package), "--checksums-sha256", digest,
                   "--output-root", str(output)]) == 0
    assert (output / "source.lock.json").is_file()
    with pytest.raises(FileExistsError):
        import_public(package=package, checksums_sha256=digest, output_root=output)
    with pytest.raises(ValueError, match="overlap"):
        import_public(package=package, checksums_sha256=digest, output_root=package / "nested")


@pytest.mark.parametrize("name", ["DiagVul", "Other", "diagvul"])
def test_publication_name_and_lineage(tmp_path, name):
    package, _, _ = package_at(tmp_path)
    meta = package / "dataset.json"
    meta.write_bytes(r.canonical({**json.loads(meta.read_bytes()), "name": name}))
    opts = dict(package=package, checksums_sha256=seal(package), output_root=tmp_path / "out")
    if name != "DiagVul":
        with pytest.raises(r.ContractError, match="Unsupported public dataset"):
            import_public(**opts)
    else:
        result = import_public(**opts)
        lineage = Path(result["dataset_path"]) / "publication.json"
        assert json.loads(lineage.read_bytes())["publication_name"] == name
