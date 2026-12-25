"""Installation metadata stays exact when locked editable sources activate."""
from __future__ import annotations

import importlib.metadata as metadata
import json
from pathlib import Path
import sys

import pytest

from diagvul.training import backend as b


def dist_info(root: Path, name: str, version: str) -> Path:
    directory = root / f"{name.replace('-', '_')}-{version}.dist-info"
    directory.mkdir()
    (directory / 'METADATA').write_text(f'Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n')
    return directory


@pytest.fixture
def installation(tmp_path, monkeypatch):
    site = tmp_path / 'lib/python3.12/site-packages'
    site.mkdir(parents=True)
    monkeypatch.setattr(b.sys, 'prefix', str(tmp_path))
    monkeypatch.setattr(b.sysconfig, 'get_paths', lambda: {'purelib': str(site), 'platlib': str(site)})
    monkeypatch.setattr(sys, 'path', [str(site), *sys.path])
    # activate_backend changes PYTHONPATH; restore its original test environment.
    monkeypatch.setenv('PYTHONPATH', '')
    for name in b.REQUIRED_PACKAGES:
        dist_info(site, name, '0.18.0' if name == 'megatron-core' else '1.0.0')
    return site


def spec_at(tmp_path: Path) -> dict:
    components = {}
    for name, module in b.COMPONENT_MODULES.items():
        root = tmp_path / name
        package = root / 'src' / Path(*module.split('.'))
        package.mkdir(parents=True)
        (package / '__init__.py').write_text('VALUE = "synthetic backend"\n')
        (root / 'LICENSE').write_text('Synthetic fixture license\n')
        components[name] = {'root': str(root), 'module': module, 'import_root': 'src',
                            'includes': ['src', 'LICENSE'], 'license_files': ['LICENSE'],
                            'source': {'fixture': True}}
    return {'components': components}


def test_source_metadata_shadowing_does_not_change_installed_lock(tmp_path, installation):
    spec = spec_at(tmp_path)
    source = Path(spec['components']['megatron_core']['root']) / 'src'
    dist_info(source, 'megatron-core', '0.18.0+source')
    before = b.create_backend_manifest(spec)
    manifest = tmp_path / 'backend.json'; manifest.write_text(json.dumps(before))
    assert metadata.version('megatron-core') == '0.18.0'
    assert before['environment']['metadata_policy'] == b.METADATA_POLICY
    previous_modules = dict(sys.modules)
    try:
        b.activate_backend(manifest)
        assert metadata.version('megatron-core') == '0.18.0+source'
        assert b.verify_backend(manifest)['environment'] == before['environment']
        for record in before['environment']['distributions'].values():
            assert not Path(record['metadata_path']).is_absolute()
            assert record['metadata_path'].startswith('lib/python3.12/site-packages/')
    finally:
        for name in tuple(sys.modules):
            if name == 'megatron' or name.startswith(('megatron.', 'llamafactory')):
                if name in previous_modules:
                    sys.modules[name] = previous_modules[name]
                else:
                    sys.modules.pop(name, None)


@pytest.mark.parametrize('change', ['same_version_metadata', 'version'])
def test_installed_metadata_content_and_version_drift_are_both_rejected(tmp_path, installation, change):
    spec = spec_at(tmp_path)
    manifest = tmp_path / 'backend.json'; manifest.write_text(json.dumps(b.create_backend_manifest(spec)))
    path = installation / 'megatron_core-0.18.0.dist-info/METADATA'
    if change == 'same_version_metadata':
        path.write_text(path.read_text() + 'Summary: Different installation metadata\n')
    else:
        path.write_text(path.read_text().replace('Version: 0.18.0', 'Version: 0.18.0+source'))
    with pytest.raises(ValueError, match='metadata identity'):
        b.verify_backend(manifest)


def test_duplicate_normalized_distribution_name_is_ambiguous(installation):
    dist_info(installation, 'Megatron.Core', '0.18.0')
    with pytest.raises(ValueError, match='Duplicate installed distribution'):
        b._environment(list(b.REQUIRED_PACKAGES))


def test_source_only_distribution_is_not_an_installed_fallback(tmp_path, installation, monkeypatch):
    source = tmp_path / 'source'; source.mkdir()
    dist_info(source, 'megatron-core', '0.18.0')
    installed = installation / 'megatron_core-0.18.0.dist-info'
    (installed / 'METADATA').unlink(); installed.rmdir()
    monkeypatch.setattr(sys, 'path', [str(source), *sys.path])
    assert metadata.version('megatron-core') == '0.18.0'
    with pytest.raises(ValueError, match='Missing interpreter-installed'):
        b._environment(list(b.REQUIRED_PACKAGES))


def test_legacy_metadata_policy_requires_explicit_rebuild(tmp_path, installation):
    spec = spec_at(tmp_path)
    old = b.create_backend_manifest(spec); old['environment'].pop('metadata_policy')
    manifest = tmp_path / 'backend.json'; manifest.write_text(json.dumps(old))
    with pytest.raises(ValueError, match='create a new manifest explicitly'):
        b.verify_backend(manifest)
