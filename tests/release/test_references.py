"""Test public reference identities using a tiny synthetic publication."""
from hashlib import sha256
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from diagvul.inference.fixed_reference import load_bound_reference_population
from diagvul.training.public_import import import_public
from tests.training.test_public_import import package_at, seal
from tools import prepare_references as refs
from tools import verify_dataset


def test_public_map_covers_both_partitions():
    mapping = refs.issue_map()
    assert len(mapping["test"]) == 1263
    assert len(mapping["test-fresh"]) == 159
    assert len(set(mapping["test"]) & set(mapping["test-fresh"])) > 0


@pytest.fixture
def imported(tmp_path, monkeypatch):
    package, _, original = package_at(tmp_path)
    path = package / "dataset.json"
    meta = json.loads(path.read_bytes())
    meta["name"] = "DiagVul"
    test = original["test"]
    issues = test[0]["info_vul"]
    issues.append({**issues[0], "issue_id": "ISSUE-2", "cwe_id": ["CWE-125"]})
    parquet = package / "test.parquet"
    pq.write_table(pa.Table.from_pylist(test, schema=pq.read_schema(parquet)), parquet)
    meta["splits"]["test"].update(sha256=refs.sha256_file(parquet), bytes=parquet.stat().st_size)
    path.write_text(json.dumps(meta))
    digest = seal(package)
    root = tmp_path / "imported"
    import_public(package=package, checksums_sha256=digest, output_root=root)
    monkeypatch.setattr(refs, "trusted_digest", lambda: digest)
    mapping = tmp_path / "issues.csv"
    mapping.write_text("split,id,issue_id\ntest,1,ISSUE-2\ntest-fresh,1,ISSUE-1\n")
    monkeypatch.setattr(refs, "MAP", mapping)
    monkeypatch.setattr(refs, "MAP_SHA256", refs.sha256_file(mapping))
    for name in ("test", "test-fresh"):
        monkeypatch.setitem(refs.EXPECTED, name, verify_dataset.Counts(2, 1, 1, 1, 0))
        public = {field: original[name][0][field] for field in refs.FIELDS}
        pin = sha256((refs.canonical_json(public) + "\n").encode()).hexdigest()
        monkeypatch.setitem(refs.PUBLIC_SHA256, name, pin)
    return root / "dataset", tmp_path / "references"


def test_distinct_issues_for_same_public_id_and_hash_binding(imported):
    dataset, output = imported
    refs.prepare(dataset, output)
    for split, expected in (("test", "CWE-125"), ("test-fresh", "CWE-787")):
        binding = json.loads((output / f"{split}.fixed_references.json").read_bytes())
        population = load_bound_reference_population(binding, resolve_path=output.joinpath)
        assert list(population) == [1]
        path = output / f"{split}.cohort.json"
        cohort = refs.load_cohort_manifest(path, refs.sha256_file(path))
        assert cohort.dataset.split == split
        assert cohort.dataset.row_count == 2
        assert cohort.select("main").ordered_ids == tuple(population)
        assert cohort.select("main").ordered_dataset_indices == (0,)
        row, selected = population[1]
        assert row["dataset_index"] == 0
        assert row["source_id"].endswith(f"/{split}/1")
        assert selected["cwe"] == expected
        (output / binding["ledger_path"]).write_text("{}\n")
        with pytest.raises(ValueError, match="checksum mismatch"):
            load_bound_reference_population(binding, resolve_path=output.joinpath)
    with pytest.raises(FileExistsError):
        refs.prepare(dataset, output)


@pytest.mark.parametrize(("mutation", "error"), [
    ("map", "Issue map SHA-256"),
    ("duplicate", "duplicate public reference"),
    ("unknown_issue", "fixed issue must be unique"),
    ("negative", "split or label mismatch"),
    ("receipt", "pinned DiagVul release"),
    ("lock", "manifest SHA-256"),
    ("evidence", "reference fields changed"),
])
def test_rejects_identity_drift_without_partial_output(imported, monkeypatch, mutation, error):
    dataset, output = imported
    if mutation == "map":
        refs.MAP.write_bytes(refs.MAP.read_bytes() + b"\n")
    elif mutation in {"duplicate", "unknown_issue", "negative"}:
        replacement = {"duplicate": "test-fresh,1,ISSUE-1\ntest-fresh,1,ISSUE-1",
                       "unknown_issue": "test-fresh,1,ABSENT", "negative": "test-fresh,2,ISSUE-1"}
        refs.MAP.write_text(refs.MAP.read_text().replace("test-fresh,1,ISSUE-1", replacement[mutation]))
        monkeypatch.setattr(refs, "MAP_SHA256", refs.sha256_file(refs.MAP))
    elif mutation == "receipt":
        monkeypatch.setattr(refs, "trusted_digest", lambda: "a" * 64)
    elif mutation == "lock":
        (dataset.parent / "source.lock.json").write_text("{}")
    elif mutation == "evidence":
        monkeypatch.setitem(refs.PUBLIC_SHA256, "test-fresh", "f" * 64)
    with pytest.raises(ValueError, match=error):
        refs.prepare(dataset, output)
    assert not output.exists()
    assert not list(output.parent.glob(".references-*"))


def test_rejects_output_inside_source_or_checkout(imported):
    dataset, _ = imported
    for path in (dataset / "new", refs.ROOT / "forbidden-reference-output"):
        with pytest.raises(ValueError, match="overlap"):
            refs.prepare(dataset, path)
