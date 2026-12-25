"""Immutable identities and explicit audits for local training checkpoints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import tempfile
from typing import Any
import warnings

import yaml

from .backend import sha256

SCHEMA = 'diagvul.training-checkpoint.v1'
KINDS = {'converted_base', 'megatron_lora', 'peft_adapter'}


def _files(root: Path) -> dict[str, dict[str, Any]]:
    result = {}
    for item in sorted(root.rglob('*')):
        if item.is_symlink() or not item.resolve().is_relative_to(root):
            raise ValueError('Checkpoint symlinks or escaping files are forbidden')
        if item.is_file():
            result[item.relative_to(root).as_posix()] = {
                'size_bytes': item.stat().st_size, 'sha256': sha256(item)}
    if not result:
        raise ValueError('Checkpoint has no files')
    return result


def _bindings(bindings: dict[str, str], kind: str) -> None:
    required = {'model_manifest_sha256', 'backend_manifest_sha256'}
    if kind in {'megatron_lora', 'peft_adapter'}:
        required.add('run_contract_sha256')
    if not isinstance(bindings, dict) or not required <= bindings.keys():
        raise ValueError('Checkpoint is missing required model/backend/run identity bindings')
    if any(not isinstance(v, str) or re.fullmatch(r'[0-9a-f]{64}', v) is None for v in bindings.values()):
        raise ValueError('Checkpoint bindings must be SHA-256 digests')


def _walk_tensors(value: Any, prefix: str = ''):
    import torch
    if isinstance(value, torch.Tensor):
        yield prefix, value
    elif isinstance(value, dict):
        for name, child in value.items():
            yield from _walk_tensors(child, f'{prefix}.{name}')
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            yield from _walk_tensors(child, f'{prefix}.{index}')


def audit_megatron_checkpoint(root: Path, *, step: int, trust_local_checkpoint: bool) -> dict[str, Any]:
    """Read trusted locally produced PyTorch artifacts; never use on downloads.

    PyTorch distributed metadata/common/RNG files use pickle. The caller must
    explicitly designate a checkpoint produced by its own locked training run.
    This audit consolidates adapter/optimizer tensors into a temporary CPU file.
    """
    if not trust_local_checkpoint:
        raise ValueError('Auditing PyTorch checkpoint objects requires trust_local_checkpoint=True')
    warnings.warn('Reading explicitly trusted local PyTorch checkpoint objects', UserWarning, stacklevel=2)
    import torch
    from torch.distributed.checkpoint import FileSystemReader
    from torch.distributed.checkpoint.format_utils import dcp_to_torch_save
    if type(step) is not int or step < 1 or root.name != f'iter_{step:07d}':
        raise ValueError('Choose the exact positive iteration directory')
    for name in ('.metadata', 'common.pt', 'train_state.pt', 'run_config.yaml'):
        if not (root / name).is_file():
            raise ValueError(f'Incomplete distributed checkpoint: {name}')
    train_state = torch.load(root / 'train_state.pt', map_location='cpu', weights_only=False)
    common = torch.load(root / 'common.pt', map_location='cpu', weights_only=False)
    config = yaml.safe_load((root / 'run_config.yaml').read_bytes())
    def scalar_int(value: Any, field: str) -> int:
        if isinstance(value, torch.Tensor) and value.numel() == 1:
            value = value.item()
        if type(value) is not int or value < 0:
            raise ValueError(f'Checkpoint {field} must be a nonnegative integer scalar')
        return value
    if not isinstance(train_state, dict) or scalar_int(train_state.get('step'), 'step') != step:
        raise ValueError('Checkpoint training state step does not match the selected iteration')
    if scalar_int(train_state.get('skipped_train_samples'), 'skipped_train_samples') != 0:
        raise ValueError('Checkpoint includes skipped training samples or lacks that state')
    consumed = scalar_int(train_state.get('consumed_train_samples'), 'consumed_train_samples')
    if consumed < 1:
        raise ValueError('Checkpoint consumed training sample count must be positive')
    if not isinstance(common, dict) or scalar_int(common.get('iteration'), 'iteration') != step:
        raise ValueError('Checkpoint common iteration differs from training state')
    for name in ('optimizer', 'opt_param_scheduler'):
        if not isinstance(common.get(name), dict) or not common[name]:
            raise ValueError(f'Resumable checkpoint lacks {name} state')
    checkpoint = config.get('checkpoint', {}) if isinstance(config, dict) else {}
    if checkpoint.get('save_optim') is not True or checkpoint.get('save_rng') is not True:
        raise ValueError('Checkpoint must preserve optimizer and RNG state')
    if not config.get('peft'):
        raise ValueError('Expected a PEFT distributed training checkpoint')
    metadata = FileSystemReader(root).read_metadata()
    storage_files = sorted({record.relative_path for record in metadata.storage_data.values()})
    if not storage_files:
        raise ValueError('Distributed checkpoint metadata has no tensor storage')
    for name in storage_files:
        path = Path(name)
        if path.is_absolute() or '..' in path.parts or not (root / path).is_file():
            raise ValueError('Distributed metadata references missing or escaping storage')
    with tempfile.TemporaryDirectory(prefix='diagvul-checkpoint-audit-') as temporary:
        consolidated_path = Path(temporary) / 'checkpoint.pt'
        dcp_to_torch_save(root, consolidated_path)
        state = torch.load(consolidated_path, map_location='cpu', weights_only=False)
        tensors = list(_walk_tensors(state))
        adapter = [name for name, _ in tensors if '.adapter.' in name or 'lora_' in name]
        optimizer = [name for name, _ in tensors if 'optimizer' in name.lower()]
        if not adapter or not optimizer:
            raise ValueError('Checkpoint must contain adapter and optimizer tensors')
        if any(t.is_floating_point() and not bool(torch.isfinite(t).all()) for _, t in tensors):
            raise ValueError('Checkpoint contains nonfinite tensor values')
        rng = state.get('rng_state', common.get('rng_state'))
        if not rng:
            raise ValueError('Checkpoint lacks distributed RNG state')
        # Check required state names structurally, not by relying on the save flag.
        def rng_records(value):
            if isinstance(value, dict):
                if 'torch_rng_state' in value:
                    yield value
                for child in value.values():
                    yield from rng_records(child)
            elif isinstance(value, (list, tuple)):
                for child in value:
                    yield from rng_records(child)
        records = list(rng_records(rng))
        required_rng = {'random_rng_state', 'np_rng_state', 'torch_rng_state',
                        'cuda_rng_state', 'rng_tracker_states'}
        if not records or any(not required_rng <= record.keys() for record in records):
            raise ValueError('Checkpoint RNG state is incomplete')
    return {'status': 'passed', 'step': step, 'tensor_count': len(tensors),
            'adapter_tensor_count': len(adapter), 'optimizer_tensor_count': len(optimizer),
            'rng_record_count': len(records), 'nonfinite_tensor_count': 0,
            'storage_files': storage_files,
            'consumed_train_samples': consumed,
            'skipped_train_samples': 0,
            'train_iters': config.get('train', {}).get('train_iters')}


def audit_adapter(root: Path) -> dict[str, Any]:
    import torch
    from safetensors import safe_open
    config_path, weights = root / 'adapter_config.json', root / 'adapter_model.safetensors'
    config = json.loads(config_path.read_bytes())
    if config.get('peft_type') != 'LORA' or type(config.get('r')) is not int or config['r'] < 1:
        raise ValueError('Exported adapter must declare a positive LoRA rank')
    if not isinstance(config.get('base_model_name_or_path'), str) or not config['base_model_name_or_path']:
        raise ValueError('Adapter must declare its base model')
    if not config.get('target_modules'):
        raise ValueError('Adapter target modules are missing')
    with safe_open(weights, framework='pt', device='cpu') as handle:
        names = list(handle.keys())
        if not names or any('lora_A' not in n and 'lora_B' not in n for n in names):
            raise ValueError('PEFT export must contain only LoRA A/B tensors')
        pairs = {n.replace('lora_A', 'lora_B') for n in names if 'lora_A' in n}
        if not pairs or pairs != {n for n in names if 'lora_B' in n}:
            raise ValueError('Exported LoRA A/B tensor pairs are incomplete')
        for name in names:
            tensor = handle.get_tensor(name)
            if tensor.ndim != 2 or not bool(torch.isfinite(tensor).all()):
                raise ValueError('Exported adapter tensor is not a finite matrix')
            rank_axis = 0 if 'lora_A' in name else 1
            if tensor.shape[rank_axis] != config['r']:
                raise ValueError('Exported adapter tensor rank differs from adapter_config')
    return {'status': 'passed', 'tensor_count': len(names), 'rank': config['r'],
            'base_model_name_or_path': config['base_model_name_or_path'],
            'nonfinite_tensor_count': 0}


def create_checkpoint_manifest(root: Path, kind: str, bindings: dict[str, str],
                               step: int | None = None, *,
                               trust_local_checkpoint: bool = False) -> dict[str, Any]:
    root = Path(root).resolve(strict=True)
    if kind not in KINDS or not root.is_dir():
        raise ValueError('Unsupported checkpoint kind or root')
    _bindings(bindings, kind)
    # Validate the filesystem before passing trusted paths into framework readers.
    before = _files(root)
    if kind == 'megatron_lora':
        audit = audit_megatron_checkpoint(root, step=step, trust_local_checkpoint=trust_local_checkpoint)
    elif kind == 'peft_adapter':
        audit = audit_adapter(root)
    else:
        metadata = [name for name in before if Path(name).name == '.metadata']
        if not metadata or not any(name.endswith('.distcp') for name in before):
            raise ValueError('Converted base lacks distributed metadata or weight shards')
        audit = {'status': 'passed', 'validation': 'converted-output-inventory',
                 'metadata_files': metadata}
    after = _files(root)
    if before != after:
        raise ValueError('Checkpoint files changed during their audit')
    return {'schema_version': SCHEMA, 'kind': kind, 'root': str(root), 'step': step,
            'bindings': bindings, 'files': after, 'audit': audit}


def validate_checkpoint_manifest(path: Path, root: Path | None = None) -> dict[str, Any]:
    manifest = json.loads(Path(path).read_bytes())
    if manifest.get('schema_version') != SCHEMA or manifest.get('kind') not in KINDS:
        raise ValueError('Unsupported checkpoint manifest')
    _bindings(manifest.get('bindings'), manifest['kind'])
    actual = Path(root or manifest['root']).resolve(strict=True)
    if not actual.is_dir() or _files(actual) != manifest.get('files'):
        raise ValueError('Checkpoint file inventory/hash drift')
    if manifest.get('audit', {}).get('status') != 'passed':
        raise ValueError('Checkpoint audit did not pass')
    if manifest['kind'] == 'megatron_lora':
        step = manifest.get('step')
        if type(step) is not int or step < 1 or actual.name != f'iter_{step:07d}':
            raise ValueError('Checkpoint selected iteration disagrees with its manifest')
        audit = manifest['audit']
        if audit.get('step') != step or audit.get('nonfinite_tensor_count') != 0:
            raise ValueError('Invalid distributed checkpoint audit')
        if any(type(audit.get(name)) is not int or audit[name] < 1 for name in
               ('adapter_tensor_count', 'optimizer_tensor_count', 'rng_record_count')):
            raise ValueError('Distributed checkpoint audit lacks resumable state')
    return {**manifest, 'root': str(actual)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    create = sub.add_parser('create')
    create.add_argument('--root', type=Path, required=True)
    create.add_argument('--kind', choices=sorted(KINDS), required=True)
    create.add_argument('--bindings', type=Path, required=True)
    create.add_argument('--step', type=int)
    create.add_argument('--trust-local-checkpoint', action='store_true')
    create.add_argument('--output', type=Path, required=True)
    verify = sub.add_parser('verify')
    verify.add_argument('--manifest', type=Path, required=True)
    verify.add_argument('--root', type=Path)
    args = parser.parse_args()
    if args.action == 'create':
        if args.output.resolve().is_relative_to(args.root.resolve()):
            raise ValueError('Write the manifest outside its immutable checkpoint payload')
        value = create_checkpoint_manifest(args.root, args.kind, json.loads(args.bindings.read_bytes()),
                                           args.step, trust_local_checkpoint=args.trust_local_checkpoint)
        with args.output.open('x', encoding='utf-8') as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write('\n')
    else:
        validate_checkpoint_manifest(args.manifest, args.root)
        print('Checkpoint identity verified')


if __name__ == '__main__':
    main()
