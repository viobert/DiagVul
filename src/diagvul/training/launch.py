"""Plan, run and explicitly resume the registered Megatron LoRA experiments.

Local JSON requests bind every external artifact. No host connection, dependency
installation, automatic latest-checkpoint selection or online tracking occurs.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from typing import Any

import yaml
from .backend import activate_backend, sha256, validate_model_manifest, verify_backend, validate_training_profile
from .checkpoint import create_checkpoint_manifest, validate_checkpoint_manifest
from .packing import validate_packed_manifest
from .recipes import canonical, checked_json, validate_recipe_manifest, write_json
from .stage2 import TRANSITIONS, validate_stage2_binding

SCHEMA = 'diagvul.megatron-run.v1'
EXPERIMENTS = {'rich': 'rich', 'schema': 'schema', 'binary': 'binary',
               **{name: target for name, (_, target, _) in TRANSITIONS.items()}}
CONFIG_FIXED = {'stage': 'sft', 'do_train': True, 'do_eval': False,
    'finetuning_type': 'lora', 'lora_target': 'all', 'lora_rank': 16,
    'lora_alpha': 32, 'lora_dropout': 0.05, 'template': 'qwen3_5_nothink',
    'cutoff_len': 114064, 'train_on_prompt': False, 'overwrite_output_dir': False,
    'report_to': 'none', 'per_device_train_batch_size': 1, 'gradient_accumulation_steps': 2,
    'bf16': True, 'tf32': True, 'seed': 42, 'tensor_model_parallel_size': 2,
    'pipeline_model_parallel_size': 1, 'context_parallel_size': 4,
    'expert_model_parallel_size': 1, 'sequence_parallel': False,
    'use_distributed_optimizer': True, 'overlap_param_gather': True,
    'overlap_grad_reduce': True, 'mixed_precision': 'bf16_mixed',
    'supervised_token_only_cross_entropy': True, 'recompute_granularity': 'full',
    'recompute_method': 'uniform', 'recompute_num_layers': 1, 'bias_activation_fusion': True,
    'apply_rope_fusion': True, 'masked_softmax_fusion': True, 'cross_entropy_loss_fusion': True,
    'use_packed_sequences': True, 'export_hf_on_finish': False,
    'trust_remote_code': False, 'disable_shuffling': False}
CONFIG_VARIABLE = {'preprocessing_num_workers', 'logging_steps', 'save_steps', 'max_steps',
    'num_train_epochs', 'learning_rate', 'lr_scheduler_type', 'warmup_steps',
    'adam_beta1', 'adam_beta2', 'adam_epsilon', 'weight_decay', 'max_grad_norm'}
CONFIG_PATHS = {'model_name_or_path', 'dataset_dir', 'dataset', 'output_dir',
                'megatron_pretrained_checkpoint', 'extra_config'}
TARGETS = ['linear_qkv', 'linear_proj', 'linear_fc1', 'linear_fc2', 'in_proj', 'out_proj']


def _path(request: dict, key: str) -> Path:
    value = request.get(key)
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError(f'{key} requires an explicit absolute local path')
    return Path(value).resolve()


def _locked(request: dict, key: str) -> tuple[Path, dict]:
    path = _path(request, key)
    return path, checked_json(path, request.get(key + '_sha256', ''))


def _validate_config(config: dict, extra: dict, experiment: str) -> None:
    if not isinstance(config, dict) or set(config) != set(CONFIG_FIXED) | CONFIG_VARIABLE | CONFIG_PATHS:
        raise ValueError('Training configuration requires exactly the explicit formal recipe fields')
    for key, value in CONFIG_FIXED.items():
        if type(config[key]) is not type(value) or config[key] != value:
            raise ValueError(f'Formal training setting differs: {key}')
    for key in ('preprocessing_num_workers', 'logging_steps', 'save_steps', 'max_steps'):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if type(config['warmup_steps']) is not int or not 0 <= config['warmup_steps'] < config['max_steps']:
        raise ValueError('Warmup steps must lie inside the explicit training schedule')
    for key in ('learning_rate', 'adam_epsilon', 'max_grad_norm'):
        if type(config[key]) not in (int, float) or not 0 < config[key] < float('inf'):
            raise ValueError(f'{key} must be finite and positive')
    for key in ('adam_beta1', 'adam_beta2', 'weight_decay'):
        if type(config[key]) not in (int, float) or not 0 <= config[key] < 1:
            raise ValueError(f'{key} must be finite in [0, 1)')
    # The paper evaluates two epochs per stage. Three-epoch direct runs remain
    # reproducible as explicit historical schedules, never as an inferred default.
    epochs = {2.0} if experiment in TRANSITIONS else {2.0, 3.0}
    if type(config['num_train_epochs']) not in (int, float) or config['num_train_epochs'] not in epochs or config['lr_scheduler_type'] != 'cosine':
        raise ValueError('Require two epochs per stage or an explicit historical three-epoch direct run, with cosine scheduling')
    fixed = {'model.attention_backend': 'flash', 'model.gradient_accumulation_fusion': False,
             'model.prepartitioned_packed_text': True,
             'model.mtp_num_layers': None,
             'model.mtp_loss_scaling_factor': 0.0, 'peft.target_modules': TARGETS, 'peft.dropout': 0.05,
             'dataset.packed_sequence_specs.num_tokenizer_workers': config['preprocessing_num_workers']}
    paths = {'dataset.packed_sequence_specs.packed_train_data_path', 'dataset.packed_sequence_specs.packed_metadata_path'}
    if (not isinstance(extra, dict) or set(extra) != set(fixed) | paths
            or any(extra[k] != v for k, v in fixed.items())
            or extra['model.gradient_accumulation_fusion'] is not False
            or extra['model.prepartitioned_packed_text'] is not True):
        raise ValueError('Extra configuration must match the explicit formal model, PEFT and packing fields')


def _checkpoint_binding(checkpoint: dict, request: dict, *, source_backend: str | None = None) -> None:
    if checkpoint['bindings']['model_manifest_sha256'] != request['model_manifest_sha256']:
        raise ValueError('Checkpoint identity differs: model_manifest_sha256')
    allowed = {request['backend_manifest_sha256']}
    if source_backend is not None:
        allowed.add(source_backend)
    if checkpoint['bindings']['backend_manifest_sha256'] not in allowed:
        raise ValueError('Checkpoint identity differs: backend_manifest_sha256')


def build_plan(request: dict[str, Any], *, allow_existing_run: bool = False) -> dict[str, Any]:
    request = json.loads(canonical(request))
    if request.get('schema_version') != SCHEMA or request.get('experiment') not in EXPERIMENTS:
        raise ValueError('Select a registered Megatron experiment')
    experiment = request['experiment']
    run = _path(request, 'run_dir')
    if run.exists() and not allow_existing_run:
        raise FileExistsError('New runs require an unused directory; use explicit resume for an existing run')
    if _path(request, 'python_executable') != Path(sys.executable).resolve():
        raise ValueError('Activate the explicitly selected training environment before planning or launching')
    devices = request.get('devices')
    if not isinstance(devices, list) or len(devices) != 8 or any(type(x) is not int or x < 0 for x in devices) or len(set(devices)) != 8:
        raise ValueError('TP2 x CP4 x DP1 requires eight explicitly selected, distinct GPU indices')
    port = request.get('master_port')
    if type(port) is not int or not 1024 <= port <= 65535:
        raise ValueError('An explicit unprivileged local rendezvous port is required')
    paths = {}
    for key in ('backend_manifest', 'model_manifest', 'dataset_manifest', 'packed_manifest', 'converted_base_manifest'):
        paths[key], _ = _locked(request, key)
    backend = verify_backend(paths['backend_manifest'])
    backend_profile = validate_training_profile(backend)
    model_root = _path(request, 'model_root')
    model = validate_model_manifest(paths['model_manifest'], model_root=model_root)
    if json.loads((model_root / 'config.json').read_bytes()).get('auto_map') or list(model_root.rglob('*.py')):
        raise ValueError('Unmanifested model Python implementations are unsupported')
    dataset = validate_recipe_manifest(paths['dataset_manifest'])
    packed = validate_packed_manifest(paths['packed_manifest'])
    if dataset['recipe'] != EXPERIMENTS[experiment] or packed['recipe'] != dataset['recipe']:
        raise ValueError('Experiment supervision differs from the prepared and packed recipes')
    for key in ('dataset_manifest_sha256', 'model_manifest_sha256', 'backend_manifest_sha256'):
        if packed[key] != request[key]:
            raise ValueError(f'Packed training artifact binds another input: {key}')
    converted = validate_checkpoint_manifest(paths['converted_base_manifest'])
    if converted['kind'] != 'converted_base':
        raise ValueError('Explicitly converted and frozen base model required')
    config_path = _path(request, 'training_config')
    if request.get('training_config_sha256') != sha256(config_path):
        raise ValueError('Training configuration SHA-256 mismatch')
    config = yaml.safe_load(config_path.read_bytes())
    extra_path, extra = _locked(request, 'extra_config')
    _validate_config(config, extra, experiment)
    expected_paths = {'model_name_or_path': str(model_root), 'dataset_dir': str(paths['dataset_manifest'].parent),
        'dataset': 'diagvul_train', 'output_dir': str(run / 'checkpoints'),
        'megatron_pretrained_checkpoint': converted['root'], 'extra_config': str(extra_path)}
    if any(config[key] != value for key, value in expected_paths.items()):
        raise ValueError('Training configuration paths differ from the frozen request bindings')
    for field, filename in [('dataset.packed_sequence_specs.packed_train_data_path', 'training.parquet'),
                             ('dataset.packed_sequence_specs.packed_metadata_path', 'metadata.json')]:
        if extra[field] != str(paths['packed_manifest'].parent / filename):
            raise ValueError('External packed paths differ from the audited artifacts')
    packing = packed['packing']
    if any(packing[k] != value for k, value in {'pack_size':114064, 'padding_multiple':8, 'seed':42,
             'template':'qwen3_5_nothink', 'packing_algorithm':'first_fit_shuffle'}.items()):
        raise ValueError('Packing settings differ from the formal 114K recipe')
    audit = json.loads((paths['packed_manifest'].parent / 'audit.json').read_bytes())
    import math
    expected_steps = math.ceil(audit['pack_rows'] * config['num_train_epochs'] / config['gradient_accumulation_steps'])
    epoch_steps = math.ceil(audit['pack_rows'] / config['gradient_accumulation_steps'])
    if config['max_steps'] != expected_steps or config['save_steps'] != epoch_steps:
        raise ValueError('Step/checkpoint schedule differs from packed rows, epochs and accumulation')
    stage = None
    if experiment in TRANSITIONS:
        stage = validate_stage2_binding(request, dataset, backend)
    elif dataset.get('selection') is not None or request.get('stage1_checkpoint_manifest') is not None:
        raise ValueError('Direct training cannot silently select a stage2 subset or initial adapter')
    _checkpoint_binding(converted, request, source_backend=stage['source_backend_manifest_sha256'] if stage else None)
    immutable_roots = [model_root, Path(converted['root']), paths['dataset_manifest'].parent, paths['packed_manifest'].parent]
    immutable_roots.extend(Path(c['root']) for c in backend['components'].values())
    if stage is not None:
        immutable_roots.append(Path(stage['checkpoint_root']))
    if any(run.is_relative_to(root.resolve()) for root in immutable_roots):
        raise ValueError('Run output must remain outside all immutable input roots')
    producer = {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
    return {'schema_version':SCHEMA, 'request':request, 'experiment':experiment,
            'model_id':model['model_id'], 'training_config':config, 'extra_config':extra,
            'stage_transition':stage, 'backend_profile':backend_profile, 'producer_files':producer,
            'command':[sys.executable, '-m', 'diagvul.training.launch', '_worker', '--run-dir', str(run)]}


def _source_unchanged(plan: dict) -> None:
    actual = {p.name:sha256(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
    if actual != plan['producer_files']:
        raise ValueError('Training wrapper source changed since the run was planned')


def _environment(plan: dict, *, resume: bool) -> dict[str, str]:
    request = plan['request']
    env = {key:value for key,value in os.environ.items() if not key.startswith(('WANDB_', 'MEGATRON_BRIDGE_'))}
    env.update(FORCE_TORCHRUN='1', CUDA_VISIBLE_DEVICES=','.join(map(str, request['devices'])), NPROC_PER_NODE='8',
        MASTER_ADDR='127.0.0.1', MASTER_PORT=str(request['master_port']),
        USE_MEGATRON_BRIDGE='1', CUDA_DEVICE_MAX_CONNECTIONS='1', TOKENIZERS_PARALLELISM='false',
        NVTE_FLASH_ATTN='1', NVTE_FUSED_ATTN='0', NVTE_UNFUSED_ATTN='0',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', WANDB_MODE='disabled')
    if plan['stage_transition'] is not None and not resume:
        env['MEGATRON_BRIDGE_PEFT_WEIGHTS_ONLY_WARM_START']='1'
    env['PYTHONPATH']=str(Path(__file__).resolve().parents[2])
    return env


def _check_devices(devices: list[int]) -> None:
    inventory = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader,nounits'], text=True)
    available = {int(line.split(',')[0]):line.split(',')[1].strip() for line in inventory.splitlines() if line.strip()}
    if any(index not in available for index in devices):
        raise ValueError('One or more explicitly selected GPUs are unavailable')
    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader,nounits'], text=True)
    if {available[index] for index in devices} & {line.strip() for line in processes.splitlines()}:
        raise ValueError('An explicitly selected GPU is occupied; existing jobs are left untouched')


def audit_training_log(path: Path, *, initial_step: int, total_steps: int,
                       stage_transition: dict | None) -> dict:
    import math
    pattern = re.compile(r'iteration\s+(\d+)/\s*(\d+)\s*\|.*?lm loss:\s*(\S+)\s*\|.*?'
                         r'grad norm:\s*(\S+)\s*\|.*?number of skipped iterations:\s*(\d+)\s*\|.*?'
                         r'number of nan iterations:\s*(\d+)')
    started = reset = False
    observed = set()
    marker = (f"Loaded PEFT adapter weights from checkpoint step {stage_transition['step']}; "
              'reset TrainState, optimizer, scheduler, and RNG for a new fine-tuning stage.') if stage_transition else None
    with path.open() as stream:
        for line in stream:
            if f'Starting training loop at iteration {initial_step}' in line:
                started = True
            if 'reset TrainState, optimizer, scheduler, and RNG' in line:
                if marker is None or marker not in line:
                    raise ValueError('Unexpected or wrong checkpoint state reset in training log')
                reset = True
            match = pattern.search(line)
            if match:
                step, total = int(match[1]), int(match[2])
                if total != total_steps or not initial_step < step <= total_steps:
                    raise ValueError('Logged training schedule differs from the explicit attempt')
                if any(not math.isfinite(float(match[i])) for i in (3, 4)) or any(int(match[i]) for i in (5, 6)):
                    raise ValueError('Training reported nonfinite loss/gradient or skipped/NaN iterations')
                observed.add(step)
    if not started or not observed or stage_transition is not None and not reset:
        raise ValueError('Training log lacks expected initialization, finite progress or stage reset evidence')
    return {'status': 'passed', 'initial_step': initial_step, 'last_logged_step': max(observed),
            'logged_steps': len(observed), 'stage_reset_verified': reset}


def run_request(request_path: Path, *, resume_checkpoint: Path | None = None,
                resume_checkpoint_sha256: str | None = None, run_contract_sha256: str | None = None) -> dict:
    request = json.loads(request_path.read_bytes())
    resume = resume_checkpoint is not None
    plan = build_plan(request, allow_existing_run=resume)
    run = Path(request['run_dir']).resolve()
    _check_devices(request['devices'])
    if resume:
        saved = checked_json(run / 'contract.json', run_contract_sha256 or '')
        if saved != plan:
            raise ValueError('Resume changes an original run input, schedule, device binding or source identity')
        checked_json(resume_checkpoint, resume_checkpoint_sha256 or '')
        checkpoint = validate_checkpoint_manifest(resume_checkpoint)
        _checkpoint_binding(checkpoint, request)
        if checkpoint['kind'] != 'megatron_lora' or checkpoint['bindings']['run_contract_sha256'] != run_contract_sha256 or Path(checkpoint['root']).parent != run / 'checkpoints':
            raise ValueError('Resume checkpoint must be an audited iteration of this exact run')
        if checkpoint['step'] >= plan['training_config']['max_steps']:
            raise ValueError('Checkpoint already reached this run schedule')
        if any(re.fullmatch(r'iter_[0-9]+', item.name) and int(item.name[5:]) > checkpoint['step']
               for item in (run / 'checkpoints').iterdir()):
            raise ValueError('Later checkpoint artifacts exist; resuming here could overwrite their history')
    else:
        run.mkdir(parents=True, exist_ok=False)
        write_json(run / 'contract.json', plan)
    with (run / '.active.lock').open('a') as active:
        fcntl.flock(active, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # The same selected checkpoint can be retried after a failed attempt;
        # each attempt remains immutable and gets its own audit/log directory.
        attempts = run / 'attempts'
        attempts.mkdir(exist_ok=True)
        prefix = f'resume_{checkpoint["step"]:07d}' if resume else 'initial'
        number = 1
        while (attempts / f'{prefix}_{number:04d}').exists():
            number += 1
        attempt = attempts / f'{prefix}_{number:04d}'
        attempt.mkdir()
        try:
            config = dict(plan['training_config']); extra = dict(plan['extra_config'])
            if resume:
                extra.update({'checkpoint.load':str(run / 'checkpoints'), 'checkpoint.ckpt_step':checkpoint['step'],
                              'checkpoint.load_optim':True, 'checkpoint.load_rng':True, 'checkpoint.finetune':False})
            elif plan['stage_transition'] is not None:
                stage = plan['stage_transition']
                extra.update({'checkpoint.load':str(Path(stage['checkpoint_root']).parent), 'checkpoint.ckpt_step':stage['step'],
                              'checkpoint.load_optim':False, 'checkpoint.load_rng':False})
            write_json(attempt / 'extra.json', extra)
            config['extra_config']=str(attempt / 'extra.json')
            with (attempt / 'train.yaml').open('x') as stream:
                yaml.safe_dump(config, stream, sort_keys=False)
            write_json(attempt / 'launch.json', {'contract_sha256':sha256(run / 'contract.json'),
                'config_sha256':sha256(attempt / 'train.yaml'), 'extra_sha256':sha256(attempt / 'extra.json'),
                'resume':resume, 'checkpoint_manifest_sha256':resume_checkpoint_sha256})
            _source_unchanged(plan)
            command=plan['command'] + ['--attempt', str(attempt)]
            started = datetime.now(timezone.utc).isoformat()
            with (attempt / 'train.log').open('x') as log:
                process=subprocess.Popen(command, env=_environment(plan,resume=resume), stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True, pass_fds=(active.fileno(),))
                write_json(attempt / 'started.json', {'pid':process.pid,'started_at':started,'command':command})
                try:
                    code=process.wait()
                except BaseException:
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGTERM)
                        try:
                            process.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait()
                    raise
            if code != 0:
                raise RuntimeError(f'Megatron worker exited with status {code}; inspect this attempt log')
            log_audit = audit_training_log(attempt / 'train.log', initial_step=checkpoint['step'] if resume else 0,
                total_steps=config['max_steps'], stage_transition=plan['stage_transition'] if not resume else None)
            write_json(attempt / 'log_audit.json', log_audit)
            step=config['max_steps']
            checkpoint_root=run / 'checkpoints' / f'iter_{step:07d}'
            result=create_checkpoint_manifest(checkpoint_root,'megatron_lora',
                {'model_manifest_sha256':request['model_manifest_sha256'],
                 'backend_manifest_sha256':request['backend_manifest_sha256'],
                 'run_contract_sha256':sha256(run / 'contract.json')},step=step,trust_local_checkpoint=True)
            write_json(attempt / 'checkpoint.manifest.json',result)
            write_json(attempt / 'completed.json',{'status':'completed','final_step':step,
                       'checkpoint_manifest_sha256':sha256(attempt / 'checkpoint.manifest.json')})
            return result
        except BaseException as error:
            write_json(attempt / 'failed.json',{'status':'failed','error_type':type(error).__name__})
            raise


def worker(run: Path, attempt: Path) -> None:
    plan=json.loads((run / 'contract.json').read_bytes())
    _source_unchanged(plan)
    if build_plan(plan['request'], allow_existing_run=True) != plan:
        raise ValueError('Worker external inputs drifted after planning')
    if attempt.resolve().parent != run.resolve() / 'attempts':
        raise ValueError('Worker attempt must belong to the selected run')
    event=json.loads((attempt / 'launch.json').read_bytes())
    for field,path in [('contract_sha256',run/'contract.json'),('config_sha256',attempt/'train.yaml'),('extra_sha256',attempt/'extra.json')]:
        if event[field] != sha256(path): raise ValueError('Worker input snapshot drift')
    activate_backend(Path(plan['request']['backend_manifest']))
    from llamafactory.cli import main as train
    sys.argv=['llamafactory-cli','train',str(attempt/'train.yaml')]
    train()


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    for action in ('plan','run','resume'):
        command=sub.add_parser(action); command.add_argument('--request',type=Path,required=True)
        if action=='resume':
            command.add_argument('--checkpoint-manifest',type=Path,required=True)
            command.add_argument('--checkpoint-manifest-sha256',required=True)
            command.add_argument('--run-contract-sha256',required=True)
    internal=sub.add_parser('_worker'); internal.add_argument('--run-dir',type=Path,required=True); internal.add_argument('--attempt',type=Path,required=True)
    args=parser.parse_args()
    if args.action=='plan': print(json.dumps(build_plan(json.loads(args.request.read_bytes())),indent=2))
    elif args.action=='_worker': worker(args.run_dir,args.attempt)
    elif args.action=='run': run_request(args.request)
    else: run_request(args.request,resume_checkpoint=args.checkpoint_manifest,
                      resume_checkpoint_sha256=args.checkpoint_manifest_sha256,run_contract_sha256=args.run_contract_sha256)


if __name__=='__main__':
    main()
