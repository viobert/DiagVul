"""Exercise the release verifier with four tiny, real Parquet files."""
import json

import pytest

from tests.training.test_public_import import package_at, seal
from tools import verify_dataset as check


@pytest.fixture
def release(tmp_path, monkeypatch):
    package, _, _ = package_at(tmp_path, missing=True)
    metadata = package / "dataset.json"
    manifest = json.loads(metadata.read_bytes())
    manifest["name"] = "DiagVul"
    metadata.write_text(json.dumps(manifest))
    pin = tmp_path / "dataset.sha256"
    pin.write_text(f"{seal(package)}  SHA256SUMS\n")
    monkeypatch.setattr(check, "PIN", pin)
    monkeypatch.setattr(check, "PROJECTS", 1)
    monkeypatch.setattr(check, "EXPECTED", {
        **{split: check.Counts(2, 1, 1, 1, 1) for split in check.SPLITS},
        "total": check.Counts(8, 4, 4, 1, 4),
    })
    return package


def test_verification_counts_shared_categories_and_non_null_projects_once(release):
    before = {p.name: p.read_bytes() for p in release.iterdir()}
    counts, projects = check.verify(release)
    assert counts["total"] == check.Counts(8, 4, 4, 1, 4)
    assert projects == 1
    assert {p.name: p.read_bytes() for p in release.iterdir()} == before


def test_resealed_archive_cannot_supply_its_own_digest(release):
    (release / "README.md").write_text("Changed after publication.")
    seal(release)
    with pytest.raises(ValueError, match="SHA256SUMS"):
        check.verify(release)


def test_pin_must_designate_exactly_one_manifest(release):
    check.PIN.write_text(check.PIN.read_text() * 2)
    with pytest.raises(ValueError, match="checksum entry"):
        check.verify(release)


@pytest.mark.parametrize("field", ["vulnerable", "nonvulnerable", "cwes", "missing_project"])
def test_valid_files_must_also_match_published_counts(release, monkeypatch, field):
    expected = check.EXPECTED["train"]._replace(**{field: 0})
    monkeypatch.setitem(check.EXPECTED, "train", expected)
    with pytest.raises(ValueError, match="train"):
        check.verify(release)


def test_project_population_drift_is_rejected(release, monkeypatch):
    monkeypatch.setattr(check, "PROJECTS", 2)
    with pytest.raises(ValueError, match="distinct project names"):
        check.verify(release)
