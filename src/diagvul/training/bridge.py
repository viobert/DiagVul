"""Explicit base conversion and selected-checkpoint PEFT export stages.

The request is a local JSON file. This entry point never downloads dependencies,
selects a latest checkpoint, resumes training, or changes the installed backend.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from .backend import activate_backend, sha256, verify_backend
from .checkpoint import create_checkpoint_manifest, validate_checkpoint_manifest
from .backend import validate_model_manifest

PARALLEL_FIELDS = {'tensor_model_parallel_size', 'pipeline_model_parallel_size',
                   'context_parallel_size', 'expert_model_parallel_size', 'sequence_parallel'}


def validate_request(request: dict[str, Any]) -> dict[str, Any]:
    if request.get('schema_version') != 'diagvul.bridge-stage.v1' or request.get('action') not in {'convert', 'export'}:
        raise ValueError('Expected an explicit bridge conversion/export request')
    for key in ('backend_manifest', 'model_manifest', 'model_root', 'output_dir'):
        if not isinstance(request.get(key), str) or not Path(request[key]).is_absolute():
            raise ValueError(f'{key} must be an explicit absolute local path')
    output = Path(request['output_dir']).resolve()
    if output.exists():
        raise FileExistsError('Bridge stage output already exists; preserve that attempt')
    backend_path, model_path = Path(request['backend_manifest']), Path(request['model_manifest'])
    model_root = Path(request['model_root']).resolve(strict=True)
    for key, path in (('backend_manifest_sha256', backend_path), ('model_manifest_sha256', model_path)):
        if request.get(key) != sha256(path):
            raise ValueError(f'Bridge request identity mismatch: {key}')
    backend = verify_backend(backend_path, request.get('backend_bindings'))
    model = validate_model_manifest(model_path, model_root=model_root)
    if (model_root / 'config.json').is_file():
        config = json.loads((model_root / 'config.json').read_bytes())
        if config.get('auto_map'):
            raise ValueError('Custom model implementations need a separate source lock and are unsupported')
    if list(model_root.rglob('*.py')):
        raise ValueError('Unmanifested model Python source is unsupported')
    roots = [model_root]
    roots.extend(Path((request.get('backend_bindings') or {}).get(name, c['root'])).resolve()
                 for name, c in backend['components'].items())
    if any(output.is_relative_to(root) for root in roots):
        raise ValueError('Bridge outputs must remain outside immutable model/backend roots')
    if request['action'] == 'convert':
        topology = request.get('parallelism')
        if not isinstance(topology, dict) or set(topology) != PARALLEL_FIELDS:
            raise ValueError('Conversion requires all five explicit parallelism settings')
        if any(type(topology[k]) is not int or topology[k] < 1 for k in PARALLEL_FIELDS - {'sequence_parallel'}):
            raise ValueError('Parallelism sizes must be positive integers')
        if topology['expert_model_parallel_size'] != 1 or topology['sequence_parallel'] is not False:
            raise ValueError('This conversion contract supports dense EP1 without sequence parallelism')
    else:
        checkpoint_path = Path(request.get('checkpoint_manifest', ''))
        if not checkpoint_path.is_absolute() or request.get('checkpoint_manifest_sha256') != sha256(checkpoint_path):
            raise ValueError('Export requires an exact selected checkpoint manifest identity')
        checkpoint = validate_checkpoint_manifest(checkpoint_path, request.get('checkpoint_root'))
        if checkpoint['kind'] != 'megatron_lora':
            raise ValueError('PEFT export requires an audited Megatron LoRA checkpoint')
        for key in ('model_manifest_sha256', 'backend_manifest_sha256'):
            if checkpoint['bindings'][key] != request[key]:
                raise ValueError('Export checkpoint was produced with another model or backend')
        if output.is_relative_to(Path(checkpoint['root'])):
            raise ValueError('Export must not modify its source checkpoint')
        if int(os.environ.get('WORLD_SIZE', '1')) != 1:
            raise ValueError('Adapter export requires a separate single-process invocation')
    return {'request': request, 'model': model, 'backend': backend}


def _write(path: Path, payload: dict[str, Any]) -> None:
    with path.open('x', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write('\n')


def run_request(request_path: Path) -> dict[str, Any] | None:
    payload = Path(request_path).read_bytes()
    request = json.loads(payload)
    validate_request(request)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    activate_backend(Path(request['backend_manifest']), request.get('backend_bindings'))
    from megatron.bridge import AutoBridge
    import torch
    import torch.distributed as dist
    rank, world = int(os.environ.get('RANK', '0')), int(os.environ.get('WORLD_SIZE', '1'))
    own_group = False
    if world > 1:
        topology = request['parallelism']
        expected = (topology['tensor_model_parallel_size'] * topology['pipeline_model_parallel_size'] *
                    topology['context_parallel_size'])
        if world != expected or not os.environ.get('CUDA_VISIBLE_DEVICES'):
            raise ValueError('Distributed conversion needs an exact explicitly allocated topology')
        torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
        if not dist.is_initialized():
            dist.init_process_group(backend='nccl')
            own_group = True
    output = Path(request['output_dir']).resolve()
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
        (output / 'request.json').write_bytes(payload)
        _write(output / 'started.json', {'action': request['action'], 'request_sha256': hashlib.sha256(payload).hexdigest()})
    if world > 1:
        dist.barrier()
    try:
        bridge = AutoBridge.from_hf_pretrained(request['model_root'], trust_remote_code=False)
        # Both conversion and export explicitly disable this optional fusion;
        # no availability-dependent compatibility fallback is selected.
        original_provider = bridge.to_megatron_provider
        def explicit_provider(*args, **kwargs):
            provider = original_provider(*args, **kwargs)
            provider.gradient_accumulation_fusion = False
            provider.mtp_enabled = False
            provider.mtp_num_layers = None
            provider.mtp_loss_scaling_factor = 0.0
            return provider
        bridge.to_megatron_provider = explicit_provider
        print('Explicit bridge policy: trust_remote_code=False, gradient_accumulation_fusion=False', flush=True)
        bindings = {key: request[key] for key in ('model_manifest_sha256', 'backend_manifest_sha256')}
        if request['action'] == 'convert':
            topology = request['parallelism']
            if world == 1 and any(topology[k] != 1 for k in PARALLEL_FIELDS - {'sequence_parallel'}):
                raise ValueError('Parallel conversion requires torchrun with the declared world size')
            provider = bridge.to_megatron_provider()
            for key, value in topology.items():
                if not hasattr(provider, key):
                    raise ValueError(f'Locked provider lacks required conversion setting: {key}')
                setattr(provider, key, value)
            provider.finalize()
            model = provider.provide_distributed_model(wrap_with_ddp=False, use_cpu_initialization=world == 1)
            checkpoint_root = output / 'megatron_pretrained'
            bridge.save_megatron_model(model, str(checkpoint_root),
                                       hf_tokenizer_path=request['model_root'],
                                       hf_tokenizer_kwargs=None, low_memory_save=True)
            if world > 1:
                dist.barrier()
            result = create_checkpoint_manifest(checkpoint_root, 'converted_base', bindings, step=0) if rank == 0 else None
        else:
            checkpoint = validate_checkpoint_manifest(Path(request['checkpoint_manifest']), request.get('checkpoint_root'))
            config = __import__('yaml').safe_load((Path(checkpoint['root']) / 'run_config.yaml').read_bytes())
            peft = config.get('peft') if isinstance(config, dict) else None
            if not isinstance(peft, dict) or not {'target_modules', 'dim', 'alpha', 'dropout'} <= peft.keys():
                raise ValueError('Export refuses incomplete PEFT configuration or backend defaults')
            adapter_root = output / 'adapter'
            bridge.export_adapter_ckpt(peft_checkpoint=checkpoint['root'], output_path=str(adapter_root))
            bindings.update(checkpoint['bindings'])
            bindings['checkpoint_manifest_sha256'] = request['checkpoint_manifest_sha256']
            result = create_checkpoint_manifest(adapter_root, 'peft_adapter', bindings, step=checkpoint['step'])
        if rank == 0:
            _write(output / 'manifest.json', result)
            _write(output / 'completed.json', {'status': 'completed', 'manifest_sha256': sha256(output / 'manifest.json')})
        return result
    except BaseException as error:
        if rank == 0:
            _write(output / 'failed.json', {'status': 'failed', 'error_type': type(error).__name__, 'error': str(error)})
        raise
    finally:
        if own_group and dist.is_initialized():
            dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--plan', action='store_true')
    args = parser.parse_args()
    if args.plan:
        validate_request(json.loads(args.request.read_bytes()))
        print('Bridge stage input identities verified')
    else:
        run_request(args.request)


if __name__ == '__main__':
    main()
