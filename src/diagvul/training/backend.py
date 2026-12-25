"""File-complete locks for externally installed training implementations.

Manifests and bindings contain installation paths and belong in ignored local
configuration. No dependency is downloaded or modified by this module.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import sysconfig
from typing import Any

SCHEMA = 'diagvul.training-backend.v1'
METADATA_POLICY = 'interpreter-sysconfig-dist-info-v1'
COMPONENT_MODULES = {'llamafactory': 'llamafactory', 'megatron_bridge': 'megatron.bridge', 'megatron_core': 'megatron.core'}
REQUIRED_COMPONENTS = set(COMPONENT_MODULES)
REQUIRED_PACKAGES = ('torch', 'transformers', 'datasets', 'accelerate', 'peft',
                     'llamafactory', 'megatron-bridge', 'megatron-core', 'numpy',
                     'PyYAML', 'safetensors', 'transformer-engine')


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate_model_manifest(path: Path, *, model_root: Path, payload: bytes | None = None) -> dict[str, Any]:
    """Recompute the declared base-model snapshot against its configured root."""
    from diagvul.modeling.infer.model_manifest import create_manifest
    manifest = json.loads(path.read_bytes() if payload is None else payload)
    if not isinstance(manifest, dict) or manifest.get('schema_version') != 'diagvul.model-manifest.v1':
        raise ValueError('Unsupported base-model manifest')
    revisions = manifest.get('source_revisions')
    if not isinstance(revisions, dict) or set(revisions) != {'weights_config_and_tokenizer'}:
        raise ValueError('Base-model manifest requires one immutable weights/config/tokenizer revision')
    observed = create_manifest(model_root, model_id=manifest.get('model_id'),
                               revision=revisions['weights_config_and_tokenizer'],
                               source=manifest.get('source'))
    if observed != manifest:
        raise ValueError('Base-model file inventory or SHA-256 differs from the frozen model manifest')
    return manifest


def _relative(value: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError('A nonempty relative path is required')
    path = Path(value)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('Source paths must remain inside their component')
    return path


def _inventory(root: Path, includes: list[str]) -> dict[str, dict[str, Any]]:
    if not isinstance(includes, list) or not includes or len(set(includes)) != len(includes):
        raise ValueError('Each component requires distinct include paths')
    result: dict[str, dict[str, Any]] = {}
    for value in includes:
        path = root / _relative(value)
        if not path.exists() or path.is_symlink():
            raise ValueError(f'Missing or symlinked source include: {value}')
        paths = [path] if path.is_file() else path.rglob('*')
        for item in paths:
            relative = item.relative_to(root)
            if '__pycache__' in relative.parts or item.suffix == '.pyc':
                continue
            if item.is_symlink() or not item.resolve().is_relative_to(root):
                raise ValueError(f'Source symlink or escape is forbidden: {relative}')
            if item.is_file():
                result[relative.as_posix()] = {'sha256': sha256(item), 'size_bytes': item.stat().st_size}
    if not result:
        raise ValueError('Source inventory is empty')
    return dict(sorted(result.items()))


def _environment(packages: list[str]) -> dict[str, Any]:
    """Lock installed distribution metadata independently of source activation.

    Editable source roots can contain egg-info/dist-info with another version.
    Those are source artifacts, not the selected interpreter's installation
    record. Only its explicit purelib/platlib dist-info directories are eligible.
    """
    def normalized(name: str) -> str:
        return re.sub(r'[-_.]+', '-', name).lower()

    if not isinstance(packages, list) or any(not isinstance(name, str) or not name.strip() for name in packages):
        raise ValueError('Backend package names must be explicit nonempty strings')
    wanted = {normalized(name): name for name in packages}
    if len(wanted) != len(packages):
        raise ValueError('Backend package names must be distinct after normalization')
    if not {normalized(name) for name in REQUIRED_PACKAGES} <= wanted.keys():
        raise ValueError('Backend lock is missing required framework/package versions')
    prefix = Path(sys.prefix).resolve(strict=True)
    paths = sysconfig.get_paths()
    roots = sorted({Path(paths[key]).resolve(strict=True) for key in ('purelib', 'platlib')})
    if any(not root.is_dir() or not root.is_relative_to(prefix) for root in roots):
        raise ValueError('Interpreter purelib/platlib must be directories inside sys.prefix')
    found: dict[str, tuple[str, dict[str, str]]] = {}
    for root in roots:
        for directory in sorted(root.glob('*.dist-info')):
            if not directory.is_dir():
                continue
            distribution = importlib.metadata.Distribution.at(directory)
            metadata = distribution.metadata
            name = metadata.get('Name')
            if not isinstance(name, str) or normalized(name) not in wanted:
                continue
            key = normalized(name)
            if key in found:
                raise ValueError(f'Duplicate installed distribution metadata: {wanted[key]}')
            path = directory / 'METADATA'
            if (directory.is_symlink() or path.is_symlink() or not path.is_file()
                    or not path.resolve().is_relative_to(root)):
                raise ValueError(f'Installed distribution metadata escapes its interpreter: {wanted[key]}')
            version = metadata.get('Version')
            if (not isinstance(version, str) or not version.strip()
                    or len(metadata.get_all('Name', [])) != 1 or len(metadata.get_all('Version', [])) != 1):
                raise ValueError(f'Invalid installed distribution metadata: {wanted[key]}')
            found[key] = (version, {'metadata_path': path.relative_to(prefix).as_posix(),
                                    'metadata_sha256': sha256(path)})
    missing = wanted.keys() - found.keys()
    if missing:
        raise ValueError('Missing interpreter-installed dist-info metadata: ' + ', '.join(sorted(wanted[key] for key in missing)))
    return {'python': platform.python_version(), 'metadata_policy': METADATA_POLICY,
            'packages': {name: found[normalized(name)][0] for name in sorted(packages)},
            'distributions': {name: found[normalized(name)][1] for name in sorted(packages)}}


def create_backend_manifest(spec: dict[str, Any]) -> dict[str, Any]:
    """Snapshot explicit source components and installed distribution versions.

    A component requires root, includes, import_root, module, license_files,
    and source (a human-readable acquisition/revision description). Include the
    entire importable package tree, not only selected patched files.
    """
    components = spec.get('components')
    if not isinstance(components, dict) or not REQUIRED_COMPONENTS <= components.keys():
        raise ValueError('LF, Megatron Bridge and Megatron Core source components are required')
    frozen = {}
    for name, component in sorted(components.items()):
        root = Path(component['root']).resolve(strict=True)
        if not root.is_dir():
            raise ValueError('Component root must be a directory')
        if not isinstance(component.get('source'), dict) or not component['source']:
            raise ValueError('Component acquisition/revision provenance must be explicit')
        source = component['source']
        if source.get('git_commit'):
            actual = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
            if actual != source['git_commit']:
                raise ValueError(f'Git revision mismatch: {name}')
        module = component.get('module')
        if not isinstance(module, str) or not module or any(not p.isidentifier() for p in module.split('.')):
            raise ValueError('Component module must be an explicit Python module name')
        if name in COMPONENT_MODULES and module != COMPONENT_MODULES[name]:
            raise ValueError(f'Incorrect module identity for backend component: {name}')
        import_root = _relative(component['import_root'])
        includes = component['includes']
        inventory = _inventory(root, includes)
        licenses = component.get('license_files')
        if not isinstance(licenses, list) or not licenses or any(p not in inventory for p in licenses):
            raise ValueError('All component license files must be included in the source inventory')
        package = import_root / Path(*module.split('.'))
        package_root = root / package
        if not package_root.is_dir():
            raise ValueError('Declared module package does not exist under its import root')
        # An omitted importable file would undermine an otherwise exact hash lock.
        package_inventory = _inventory(root, [package.as_posix()])
        if not package_inventory.keys() <= inventory.keys():
            raise ValueError('Include the entire importable component package tree')
        frozen[name] = {'root': str(root), 'includes': includes,
                        'import_root': import_root.as_posix(), 'module': module,
                        'source': source, 'license_files': licenses, 'files': inventory}
    packages = spec.get('packages', list(REQUIRED_PACKAGES))
    if not isinstance(packages, list) or len(set(packages)) != len(packages):
        raise ValueError('Packages must be distinct distribution names')
    return {'schema_version': SCHEMA, 'components': frozen, 'environment': _environment(packages)}


def verify_backend(manifest_path: Path, bindings: dict[str, Path] | None = None,
                   verify_environment: bool = True) -> dict[str, Any]:
    """Rehash every source file and reject missing, changed, or extra files."""
    manifest = json.loads(Path(manifest_path).read_bytes())
    if manifest.get('schema_version') != SCHEMA:
        raise ValueError('Unsupported training-backend manifest')
    components = manifest.get('components')
    if not isinstance(components, dict) or not REQUIRED_COMPONENTS <= components.keys():
        raise ValueError('Incomplete backend component lock')
    if bindings and set(bindings) - set(components):
        raise ValueError('Unknown backend component binding')
    for name, component in components.items():
        if name in COMPONENT_MODULES and component.get('module') != COMPONENT_MODULES[name]:
            raise ValueError(f'Incorrect module identity for backend component: {name}')
        root = Path((bindings or {}).get(name, component['root'])).resolve(strict=True)
        if _inventory(root, component['includes']) != component['files']:
            raise ValueError(f'Backend source inventory/hash drift: {name}')
        if any(p not in component['files'] for p in component['license_files']):
            raise ValueError('Backend license is not source-bound')
        package = _relative(component['import_root']) / Path(*component['module'].split('.'))
        if not _inventory(root, [package.as_posix()]).keys() <= component['files'].keys():
            raise ValueError('Backend package is not completely source-bound')
    if verify_environment:
        if manifest.get('environment', {}).get('metadata_policy') != METADATA_POLICY:
            raise ValueError('Backend lock lacks the interpreter metadata policy; create a new manifest explicitly')
        if _environment(list(manifest['environment']['packages'])) != manifest['environment']:
            raise ValueError('Backend Python/distribution versions or metadata identity differ from their lock')
    return manifest


validate_backend_manifest = verify_backend


def validate_training_profile(manifest: dict[str, Any]) -> dict[str, Any]:
    """Require the reviewed pure-text interfaces before planning model execution."""
    bundle = Path(__file__).parents[1] / 'resources' / 'patches'
    names = ('qwen-output-processor-provenance.json', 'prepartitioned-packed-text-provenance.json')
    payloads = {name: json.loads((bundle / name).read_bytes()) for name in names}
    if any(p.get('schema_version') != 'diagvul.backend-compatibility-patch.v1'
           for p in payloads.values()):
        raise ValueError('Unsupported packaged training capability provenance')
    hook = payloads[names[0]]['upstream']
    requirements = {'megatron_bridge': {hook['path']: hook['after_sha256']}, 'megatron_core': {}}
    for kind, component in (('bridge', 'megatron_bridge'), ('core', 'megatron_core')):
        for path, record in payloads[names[1]]['patches'][kind]['files'].items():
            if path in requirements[component]:
                raise ValueError('Conflicting packaged training capability requirements')
            requirements[component][path] = record['after_sha256']
    for component, required in requirements.items():
        files = manifest['components'].get(component, {}).get('files', {})
        for path, expected in required.items():
            if files.get(path, {}).get('sha256') != expected:
                raise ValueError(
                    f'Training backend lacks the reviewed packed-text capability: {component}/{path}; '
                    'apply the published compatibility patches to new source trees and create new locks'
                )
    return {'name': 'qwen35-prepartitioned-packed-text-v1', 'required_sources': requirements,
            'provenance_sha256': {name: sha256(bundle / name) for name in names}}


def activate_backend(manifest_path: Path, bindings: dict[str, Path] | None = None) -> dict[str, Any]:
    """Validate and activate source roots, rejecting already-imported substitutes."""
    manifest = verify_backend(manifest_path, bindings)
    roots = {}
    for name, component in manifest['components'].items():
        root = Path((bindings or {}).get(name, component['root'])).resolve(strict=True)
        roots[name] = root
        directory = str(root / component['import_root'])
        if directory not in sys.path:
            sys.path.insert(0, directory)
    # Child interpreters (including LF's torchrun) need the identical import roots.
    import_paths = [str(roots[name] / c['import_root']) for name, c in manifest['components'].items()]
    os.environ['PYTHONPATH'] = os.pathsep.join(import_paths + [p for p in sys.path if p])
    for name, component in manifest['components'].items():
        module = importlib.import_module(component['module'])
        origin = getattr(module, '__file__', None)
        expected = (roots[name] / component['import_root'] / Path(*component['module'].split('.'))).resolve()
        if origin is None or not Path(origin).resolve().is_relative_to(expected):
            raise ValueError(f'Imported backend module is outside its locked root: {name}')
        for module_name, loaded in tuple(sys.modules.items()):
            if module_name == component['module'] or module_name.startswith(component['module'] + '.'):
                loaded_origin = getattr(loaded, '__file__', None)
                locations = list(getattr(loaded, '__path__', []))
                if loaded_origin is not None:
                    locations.append(loaded_origin)
                if any(not Path(location).resolve().is_relative_to(expected) for location in locations):
                    raise ValueError(f'Previously imported backend submodule escapes its lock: {module_name}')
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    create = commands.add_parser('create')
    create.add_argument('--spec', type=Path, required=True)
    create.add_argument('--output', type=Path, required=True)
    verify = commands.add_parser('verify')
    verify.add_argument('--manifest', type=Path, required=True)
    verify.add_argument('--bindings', type=Path)
    args = parser.parse_args()
    if args.action == 'create':
        payload = create_backend_manifest(json.loads(args.spec.read_bytes()))
        with args.output.open('x', encoding='utf-8') as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write('\n')
    else:
        bindings = json.loads(args.bindings.read_bytes()) if args.bindings else None
        verify_backend(args.manifest, bindings)
        print('Backend source and environment lock verified')


if __name__ == '__main__':
    main()
