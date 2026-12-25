"""Verify second-stage IDs and the identities of both supervision recipes.

The published selection records the original ranking before IDs were reassigned.
Other datasets use project quotas and deterministic ranks over their own rows.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

from .backend import verify_backend
from .checkpoint import validate_checkpoint_manifest
from .packing import validate_packed_manifest
from .recipes import (ContractError, canonical, checked_json, sha256,
                      validate_recipe_manifest, verify_pairing, write_json)

MODES = {'balanced', 'natural'}
TRANSITIONS = {
    'rich_to_schema_balanced': ('rich', 'schema', 'balanced'),
    'rich_to_schema_natural': ('rich', 'schema', 'natural'),
    'binary_to_schema_balanced': ('binary', 'schema', 'balanced'),
    'binary_to_binary_balanced': ('binary', 'binary', 'balanced'),
}
# Check both identities against the release independently of user-supplied files.
TRAIN_METADATA_SHA256 = 'e7745d988f7874ed5e06c0bd34dcbf49252789036c7d41da59911e9403aac7f4'
BALANCED_IDS_SHA256 = '2b25110bad919887a24675790c75b944f8dc32f4d44a2947d8fb6357749ad75e'
# Verify setup.py after applying the DiagVul stage-two patch.
# The adapter weights carry over and TrainState starts fresh.
WARM_START_SETUP = 'src/megatron/bridge/training/setup.py'
WARM_START_SHA256 = '192392ac4b2830bfd882278d82e94f92cb5410dd34ccb7d09c0a9da045664a94'


def quotas(counts: dict[str, int], target: int) -> dict[str, int]:
    if not counts or any(type(n) is not int or n < 1 for n in counts.values()):
        raise ContractError('Quota groups must be nonempty positive source counts.')
    total = sum(counts.values())
    if type(target) is not int or not 0 <= target <= total:
        raise ContractError('Requested quota lies outside the source population.')
    result = {name: count * target // total for name, count in counts.items()}
    order = sorted(counts, key=lambda name: (-(counts[name] * target % total), name))
    for name in order[:target - sum(result.values())]:
        result[name] += 1
    return result


def _public_ids(rows: list[dict], payload: bytes | None) -> set[int] | None:
    if payload is None and not any(row['source_id'].startswith('publication:') for row in rows):
        return None
    identity = hashlib.sha256()
    for row in rows:
        # Public imports encode missing projects as the empty string in lineage.
        identity.update(canonical([row['id'], row['project'] or None, row['label'] == 'VUL']) + b'\n')
    if identity.hexdigest() != TRAIN_METADATA_SHA256:
        if payload is None:
            return None
        raise ContractError('Train ID, project, label or order differs from the published split.')
    if payload is None:
        raise ContractError('Published Train requires --balanced-train-ids for balanced selection.')
    package, separator, _ = rows[0]['source_id'].partition('/')
    if not separator or not re.fullmatch(r'publication:sha256:[a-f0-9]{64}', package):
        raise ContractError('Expected a checksummed public training package.')
    for i, row in enumerate(rows, 1):
        if (row.get('source_split') != 'train' or row['id'] != i
                or row['source_id'] != f'{package}/train/{i}'):
            raise ContractError('The public Train identities must belong to one package in release order.')
    if hashlib.sha256(payload).hexdigest() != BALANCED_IDS_SHA256:
        raise ContractError('Balanced Train ID checksum differs from the publication.')
    return {int(line) for line in payload.splitlines()}


def select_positions(rows: list[dict], mode: str, seed: int, *,
                     balanced_ids: bytes | None = None) -> tuple[list[int], dict]:
    if mode not in MODES or type(seed) is not int:
        raise ContractError('An explicit retained selection mode and integer seed are required.')
    labels = Counter(row.get('label') for row in rows)
    if set(labels) != {'VUL', 'NOVUL'}:
        raise ContractError('Stage-2 source must contain both VUL and NOVUL rows.')
    for index, row in enumerate(rows):
        if row.get('source_index') != index or row.get('split') != 'train':
            raise ContractError('Stage-2 selection requires the complete ordered training recipe.')
        if not isinstance(row.get('project'), str) or not isinstance(row.get('source_id'), str):
            raise ContractError('Project and source identities must be explicit strings.')
    if balanced_ids is not None and (mode != 'balanced' or seed != 42):
        raise ContractError('Published Train IDs require balanced selection with seed 42.')
    public = _public_ids(rows, balanced_ids) if mode == 'balanced' else None
    target = 2 * labels['VUL']
    target_labels = {'VUL': labels['VUL'], 'NOVUL': labels['VUL']} if mode == 'balanced' else quotas(dict(labels), target)
    selected = []
    project_counts = {}
    for label in sorted(labels):
        groups = defaultdict(list)
        for row in rows:
            if row['label'] == label:
                groups[row['project']].append(row)
        allocation = quotas({project: len(values) for project, values in groups.items()}, target_labels[label])
        project_counts[label] = {project: {'source': len(groups[project]), 'selected': count}
                                 for project, count in sorted(allocation.items())}
        for project, values in sorted(groups.items()):
            if public is not None:
                picked = [row['source_index'] for row in values if row['id'] in public]
                if len(picked) != allocation[project]:
                    raise ContractError('Published Train IDs fail the project quotas.')
                selected.extend(picked)
                continue
            def rank(row):
                parts = (seed, row['project'], row['source_id'], row['id'], row['source_index'])
                return hashlib.sha256('\0'.join(map(str, parts)).encode()).hexdigest(), row['source_index']
            selected.extend(row['source_index'] for row in sorted(values, key=rank)[:allocation[project]])
    selected.sort()
    selection = {'mode': mode, 'seed': seed, 'source_rows': len(rows), 'source_labels': dict(labels),
        'target_rows': target, 'target_labels': target_labels, 'project_label_counts': project_counts,
        'algorithm': 'hamilton-project-sha256-v1', 'preserve_source_order': True,
        'selected_source_indices_sha256': hashlib.sha256(''.join(f'{i}\n' for i in selected).encode()).hexdigest()}
    if public is not None:
        selection.update(algorithm='diagvul-balanced-ids-v1', train_metadata_sha256=TRAIN_METADATA_SHA256,
                         balanced_ids_sha256=BALANCED_IDS_SHA256)
    return selected, selection


def _source_files(source: dict, mode: str) -> list[str]:
    if (source.get('selection') is not None or
            not any((source.get('recipe'), mode) == (target, policy)
                    for _, target, policy in TRANSITIONS.values())):
        raise ContractError('Select an allowed second-stage subset from a complete source recipe.')
    return sorted(set(source['files']) - {'samples.jsonl', 'lineage.jsonl'})


def prepare_subset(*, source_manifest: Path, source_manifest_sha256: str,
                   mode: str, seed: int, output_dir: Path,
                   balanced_train_ids: Path | None = None) -> dict[str, Any]:
    source_manifest = source_manifest.resolve(strict=True)
    checked_json(source_manifest, source_manifest_sha256)
    source = validate_recipe_manifest(source_manifest)
    files = _source_files(source, mode)
    if output_dir.exists() or output_dir.resolve().is_relative_to(source_manifest.parent):
        raise ContractError('Stage-2 output must be unused and outside its immutable source.')
    with (source_manifest.parent / 'lineage.jsonl').open() as stream:
        rows = [json.loads(line) for line in stream]
    ids = None if balanced_train_ids is None else balanced_train_ids.read_bytes().replace(b'\r\n', b'\n')
    positions, selection = select_positions(rows, mode, seed, balanced_ids=ids)
    selection.update(source_recipe_manifest=str(source_manifest), source_recipe_manifest_sha256=source_manifest_sha256)
    output_dir.mkdir(parents=True, exist_ok=False)
    try:
        for name in files:
            (output_dir / name).write_bytes((source_manifest.parent / name).read_bytes())
        selected = set(positions)
        with (source_manifest.parent / 'samples.jsonl').open('rb') as inputs, \
                (output_dir / 'samples.jsonl').open('xb') as samples, \
                (output_dir / 'lineage.jsonl').open('xb') as lineage:
            output_index = 0
            for index, raw in enumerate(inputs):
                if index in selected:
                    samples.write(raw)
                    lineage.write(canonical({**rows[index], 'output_index': output_index}) + b'\n')
                    output_index += 1
        checked_json(source_manifest, source_manifest_sha256)
        validate_recipe_manifest(source_manifest)
        result = {**source, 'rows': len(positions), 'labels': selection['target_labels'],
                  'selection': selection, 'converter_sha256': sha256(Path(__file__)),
                  'files': {p.name: sha256(p) for p in output_dir.iterdir() if p.is_file()}}
        write_json(output_dir / 'manifest.json', result)
        validate_recipe_manifest(output_dir / 'manifest.json')
        return result
    except BaseException as error:
        write_json(output_dir / 'failure.json', {'status': 'failed', 'error_type': type(error).__name__})
        raise


def validate_selection(path: Path, manifest: dict) -> None:
    selection = manifest['selection']
    if not isinstance(selection, dict):
        raise ContractError('Stage-2 selection must declare its exact source.')
    source_path = Path(selection['source_recipe_manifest'])
    if not source_path.is_absolute() or source_path.resolve() == path.resolve():
        raise ContractError('Stage-2 source must be an external absolute manifest path.')
    source = checked_json(source_path, selection['source_recipe_manifest_sha256'])
    if source.get('selection') is not None or source.get('recipe') != manifest['recipe']:
        raise ContractError('Nested selection and recipe substitutions are forbidden.')
    source = validate_recipe_manifest(source_path)
    files = _source_files(source, selection['mode'])
    with (source_path.parent / 'lineage.jsonl').open() as stream:
        rows = [json.loads(line) for line in stream]
    ids = None
    if selection.get('algorithm') == 'diagvul-balanced-ids-v1':
        # Recheck the actual subset in order, without a dependency on the original CLI path.
        with (path.parent / 'lineage.jsonl').open() as stream:
            ids = b''.join(canonical(json.loads(line)['id']) + b'\n' for line in stream)
    positions, expected = select_positions(rows, selection['mode'], selection['seed'], balanced_ids=ids)
    expected.update(source_recipe_manifest=str(source_path), source_recipe_manifest_sha256=sha256(source_path))
    if selection != expected or manifest['rows'] != len(positions) or manifest['labels'] != expected['target_labels']:
        raise ContractError('Stage-2 selection differs from deterministic source sampling.')
    for key in ('dataset_fingerprint', 'source_manifest_sha256'):
        if manifest[key] != source[key]:
            raise ContractError('Stage-2 changed its frozen release identity.')
    for name in files:
        if manifest['files'][name] != source['files'][name]:
            raise ContractError('Stage-2 changed its source prompt or dataset format.')
    wanted = set(positions)
    with (source_path.parent / 'samples.jsonl').open('rb') as source_stream, \
            (path.parent / 'samples.jsonl').open('rb') as samples, \
            (path.parent / 'lineage.jsonl').open() as lineage:
        output_index = 0
        for index, raw in enumerate(source_stream):
            if index in wanted:
                if samples.readline() != raw or json.loads(lineage.readline()) != {**rows[index], 'output_index': output_index}:
                    raise ContractError('Selected records or lineage differ from their source.')
                output_index += 1
        if samples.readline() or lineage.readline():
            raise ContractError('Unexpected extra selected records.')


def validate_backend_transition(prior: dict, current: dict) -> None:
    """Only the recovered weights-only setup implementation may differ."""
    if prior['environment'] != current['environment'] or set(prior['components']) != set(current['components']):
        raise ContractError('Stage transition cannot change the backend environment/components.')
    for name, old in prior['components'].items():
        new = current['components'][name]
        for key in ('module', 'includes', 'import_root', 'license_files'):
            if old[key] != new[key]:
                raise ContractError('Stage transition changed a backend source boundary.')
        before, after = old['files'], new['files']
        changed = {key for key in before.keys() | after.keys() if before.get(key) != after.get(key)}
        allowed = {WARM_START_SETUP} if name == 'megatron_bridge' else set()
        if changed - allowed:
            raise ContractError('Unaudited backend changes between stages.')
    setup = current['components']['megatron_bridge']['files'].get(WARM_START_SETUP, {})
    if setup.get('sha256') != WARM_START_SHA256:
        raise ContractError('Stage-2 requires the audited weights-only warm-start setup implementation.')


def _epoch_two(prior: dict) -> dict:
    """Bind the selected checkpoint to the source run's actual save schedule.

    Two-epoch paper runs select their final checkpoint, including an odd final
    accumulation batch. Historical three-epoch runs keep their frozen second
    save; relabeling those checkpoints with a new epoch formula is forbidden.
    """
    request, cfg = prior['request'], prior['training_config']
    packed_path = Path(request.get('packed_manifest', ''))
    if not packed_path.is_absolute():
        raise ContractError('Stage 1 requires its absolute packed manifest path.')
    checked_json(packed_path, request.get('packed_manifest_sha256', ''))
    packed = validate_packed_manifest(packed_path)
    if packed.get('recipe') != prior['experiment'] or any(packed.get(key) != request[key] for key in
            ('dataset_manifest_sha256', 'model_manifest_sha256', 'backend_manifest_sha256')):
        raise ContractError('Stage 1 packing differs from its frozen run inputs.')
    audit = json.loads((packed_path.parent / 'audit.json').read_bytes())
    packs, accumulation = audit.get('pack_rows'), cfg.get('gradient_accumulation_steps')
    epochs = cfg.get('num_train_epochs')
    if (type(packs) is not int or packs < 1 or type(accumulation) is not int or accumulation < 1
            or type(epochs) not in (int, float) or epochs not in (2.0, 3.0)):
        raise ContractError('Stage 1 needs a positive audited packing population and explicit two/three-epoch schedule.')
    save_steps = math.ceil(packs / accumulation)
    max_steps = math.ceil(packs * epochs / accumulation)
    if cfg.get('save_steps') != save_steps or cfg.get('max_steps') != max_steps:
        raise ContractError('Stage 1 schedule differs from its audited packed population.')
    return {'step': max_steps if epochs == 2.0 else 2 * save_steps,
            'source_pack_rows': packs,
            'selection': 'paper_two_epoch_final' if epochs == 2.0 else 'historical_second_save'}


def validate_stage2_binding(request: dict, dataset: dict, backend: dict) -> dict:
    if request.get('experiment') not in TRANSITIONS:
        raise ContractError('Unknown stage transition.')
    initial, target, mode = TRANSITIONS[request['experiment']]
    selection = dataset.get('selection')
    if (dataset.get('recipe') != target or not isinstance(selection, dict)
            or selection.get('mode') != mode or selection.get('seed') != 42):
        raise ContractError('Stage 2 requires its matching recipe and selection policy.')
    paths = {}
    for name in ('stage1_checkpoint_manifest', 'stage1_run_contract'):
        path = Path(request.get(name, ''))
        if not path.is_absolute():
            raise ContractError('Stage 2 requires absolute checkpoint and run-contract paths.')
        paths[name] = path
        checked_json(path, request.get(name + '_sha256', ''))
    checkpoint = validate_checkpoint_manifest(paths['stage1_checkpoint_manifest'])
    prior = checked_json(paths['stage1_run_contract'], request['stage1_run_contract_sha256'])
    if (prior.get('schema_version') != 'diagvul.megatron-run.v1' or prior.get('experiment') != initial
            or prior.get('request', {}).get('experiment') != initial):
        raise ContractError('The first-stage experiment differs from the requested transition.')
    selected = _epoch_two(prior)
    if (checkpoint['kind'] != 'megatron_lora' or checkpoint['step'] != selected['step']
            or checkpoint['step'] > prior['training_config']['max_steps']):
        raise ContractError('Stage 2 requires the selected epoch-2 checkpoint.')
    if checkpoint['bindings']['run_contract_sha256'] != request['stage1_run_contract_sha256']:
        raise ContractError('The checkpoint belongs to another source run.')
    for key in ('model_manifest_sha256', 'backend_manifest_sha256'):
        if checkpoint['bindings'][key] != prior['request'][key]:
            raise ContractError('Checkpoint model/backend bindings differ from its run.')
    if prior['request']['model_manifest_sha256'] != request['model_manifest_sha256']:
        raise ContractError('Stage transition cannot change the base model.')
    prior_backend_path = Path(prior['request']['backend_manifest'])
    checked_json(prior_backend_path, prior['request']['backend_manifest_sha256'])
    validate_backend_transition(verify_backend(prior_backend_path), backend)
    initial_path = Path(prior['request']['dataset_manifest'])
    checked_json(initial_path, prior['request']['dataset_manifest_sha256'])
    full = validate_recipe_manifest(initial_path)
    if full['recipe'] != initial or full.get('selection') is not None:
        raise ContractError('Stage 1 must use its complete supervision recipe.')
    source_path = Path(selection['source_recipe_manifest'])
    checked_json(source_path, selection['source_recipe_manifest_sha256'])
    if initial == target and prior['request']['dataset_manifest_sha256'] != selection['source_recipe_manifest_sha256']:
        raise ContractError('Label-only continuation must use the original binary source recipe.')
    verify_pairing(initial_path, source_path)
    return {'checkpoint_root': checkpoint['root'], 'step': checkpoint['step'],
        'source_checkpoint_selection': selected,
        'source_backend_manifest_sha256': prior['request']['backend_manifest_sha256'],
        'load_optimizer': False, 'load_scheduler': False, 'load_rng': False,
        'reset_train_state': True, 'warm_start_setup_sha256': WARM_START_SHA256}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-manifest', type=Path, required=True)
    parser.add_argument('--source-manifest-sha256', required=True)
    parser.add_argument('--mode', choices=sorted(MODES), required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--balanced-train-ids', type=Path,
                        help='Use the published balanced-train-ids.txt with the matching Train release.')
    parser.add_argument('--output-dir', type=Path, required=True)
    result = prepare_subset(**vars(parser.parse_args(argv)))
    print(json.dumps({'status': result['status'], 'rows': result['rows'], 'labels': result['labels']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
