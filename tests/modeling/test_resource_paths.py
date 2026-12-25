"""Keep configuration confinement correct when a checkout is reached by symlink."""
from pathlib import Path

import pytest

from diagvul.modeling.eval import binary_metrics


def test_evaluation_contract_inside_symlinked_root_is_allowed(tmp_path, monkeypatch):
    actual = tmp_path / "storage" / "resources"
    actual.mkdir(parents=True)
    contract = actual / "contract.toml"
    contract.write_text("name = \"fixture\"\n")
    logical = tmp_path / "workspace"
    logical.symlink_to(actual, target_is_directory=True)
    monkeypatch.setattr(binary_metrics, "PROJECT_ROOT", logical)
    assert binary_metrics._project_config_path(Path("contract.toml"), kind="contract") == contract
    assert binary_metrics._project_config_path(logical / "contract.toml", kind="contract") == contract


def test_symlinked_root_still_rejects_external_contract(tmp_path, monkeypatch):
    actual = tmp_path / "resources"
    actual.mkdir()
    logical = tmp_path / "workspace"
    logical.symlink_to(actual, target_is_directory=True)
    outside = tmp_path / "external.toml"
    outside.write_text("name = \"outside\"\n")
    monkeypatch.setattr(binary_metrics, "PROJECT_ROOT", logical)
    with pytest.raises(ValueError, match="inside the project root"):
        binary_metrics._project_config_path(outside, kind="contract")
