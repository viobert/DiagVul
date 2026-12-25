"""Installed inference resolves package resources and snapshots external inputs."""

import json
from pathlib import Path

import pytest

from diagvul.common.resources import resource_path
from diagvul.inference.artifacts import ArtifactStore
from diagvul.inference.config import RunConfig, implementation_sources, sha256_file
from diagvul.inference.runner import _snapshot_paths


def test_package_assets_are_independent_of_workspace(tmp_path):
    config = RunConfig(tmp_path / 'config.yaml', tmp_path, {})
    expected = resource_path('prompts/infer/binary/semantic_label.yaml')
    assert config.path('prompts/infer/binary/semantic_label.yaml') == expected
    assert config.path('dataset') == tmp_path / 'dataset'
    absolute = tmp_path / 'my-custom-prompt.yaml'
    assert config.path(str(absolute)) == absolute
    with pytest.raises(FileNotFoundError):
        config.path('prompts/not-installed.yaml')


def test_snapshot_includes_installed_code_and_content_bound_external_inputs(tmp_path):
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    external = tmp_path / 'outside.yaml'
    external.write_text('synthetic: fixture\n')
    config = RunConfig(external, workspace, {
        'task': 'binary_semantic',
        'prompt': {'path': 'prompts/infer/binary/semantic_label.yaml'},
    })
    paths = _snapshot_paths(config)
    assert any(path.name == 'runner.py' for path in paths)
    sources = implementation_sources()
    shared_metric = sources['modeling/eval/metrics/binary.py']
    assert shared_metric in paths
    effective = config.effective_contract(run_id='synthetic', smoke_count=None, concurrency=None)
    assert effective['implementation']['source_files'] == {
        name: sha256_file(path) for name, path in sources.items()
    }
    store = ArtifactStore(run_dir=workspace / 'run', run_id='synthetic',
                          effective_contract={}, selection={}, project_root=workspace,
                          snapshot_paths=paths)
    store._snapshot_contract_files()
    snapshot = workspace / 'run/contract_snapshot'
    manifest = json.loads((snapshot / 'manifest.json').read_text())
    assert any(row['path'].startswith('package/diagvul/inference/') for row in manifest['files'])
    assert any(row['path'] == 'package/diagvul/modeling/eval/metrics/binary.py' for row in manifest['files'])
    assert any(row['path'] == f'external/{sha256_file(external)}/outside.yaml' for row in manifest['files'])
    for row in manifest['files']:
        assert not Path(row['path']).is_absolute()
        assert sha256_file(snapshot / row['path']) == row['sha256']


def test_shared_metric_change_alone_refuses_resume(tmp_path, monkeypatch):
    from diagvul.inference import config as config_module
    config = RunConfig(tmp_path / 'config.yaml', tmp_path, {})
    original = config.effective_contract(run_id='synthetic', smoke_count=None, concurrency=None)
    selection = {'ordered_ids_sha256': 'a' * 64}
    store = ArtifactStore(run_dir=tmp_path / 'run', run_id='synthetic',
                          effective_contract=original, selection=selection, project_root=tmp_path,
                          snapshot_paths=[])
    store.prepare()
    before = store.manifest_path.read_bytes()
    shared = implementation_sources()['modeling/eval/metrics/binary.py']
    monkeypatch.setattr(config_module, 'sha256_file',
                        lambda path: 'b' * 64 if path == shared else sha256_file(path))
    changed = config.effective_contract(run_id='synthetic', smoke_count=None, concurrency=None)
    prior_files = original['implementation']['source_files']
    changed_files = changed['implementation']['source_files']
    assert [name for name in prior_files if prior_files[name] != changed_files[name]] == [
        'modeling/eval/metrics/binary.py'
    ]
    resumed = ArtifactStore(run_dir=store.run_dir, run_id='synthetic',
                            effective_contract=changed, selection=selection, project_root=tmp_path,
                            snapshot_paths=[])
    with pytest.raises(ValueError, match='effective contract changed'):
        resumed.prepare()
    assert store.manifest_path.read_bytes() == before
