"""Preflight and pack locked recipe data with exact token/mask lineage audits.

The external, separately locked Megatron backend owns tokenization and packing.
DiagVul verifies its output against each original message sequence and rejects
truncation, changed assistant masks, missing rows and ambiguous identities.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable
from .recipes import ContractError, canonical, checked_json, sha256, validate_files, validate_recipe_manifest, write_json


def _vector(value: Any, *, mask: bool = False) -> list[int]:
    if hasattr(value, 'tolist'):
        value = value.tolist()
    if not isinstance(value, list) or not value:
        raise ContractError('Token and mask vectors must be nonempty lists.')
    if mask:
        if any(type(x) not in {bool, int, float} or x not in (0, 1) for x in value):
            raise ContractError('Assistant masks must contain only boolean/zero/one values.')
    elif any(type(x) is not int or x < 0 for x in value):
        raise ContractError('Token IDs must be nonnegative integers.')
    return [int(x) for x in value]


def segment_signature(input_ids: Any, loss_mask: Any) -> str:
    ids, mask = _vector(input_ids), _vector(loss_mask, mask=True)
    if len(ids) != len(mask):
        raise ContractError('Token and mask lengths differ.')
    return hashlib.sha256(canonical({'input_ids': ids, 'loss_mask': mask})).hexdigest()


def expected_segment(input_ids: Any, loss_mask: Any, *, padding_multiple: int,
                     pad_id: int, pack_size: int) -> tuple[list[int], list[int]]:
    """Apply audited Bridge padding and next-token mask shift, without truncation."""
    ids, mask = _vector(input_ids), _vector(loss_mask, mask=True)
    if len(ids) != len(mask) or not any(mask) or all(mask):
        raise ContractError('Untruncated assistant masks must match IDs and distinguish prompt tokens.')
    if type(padding_multiple) is not int or padding_multiple < 1 or type(pack_size) is not int or pack_size < 1:
        raise ContractError('Packing length and padding multiple must be positive integers.')
    if type(pad_id) is not int or pad_id < 0:
        raise ContractError('An explicit nonnegative padding token ID is required.')
    if padding_multiple > 1:
        logical = ((len(ids) + padding_multiple - 1) // padding_multiple) * padding_multiple
        if logical > pack_size:
            raise ContractError('Untruncated padded source segment exceeds the pack size.')
        count = logical + 1 - len(ids)
        ids, mask = ids + [pad_id] * count, mask + [0] * count
    elif len(ids) - 1 > pack_size:
        raise ContractError('Untruncated source segment exceeds the pack size.')
    shifted = mask[1:] + [0]
    if not any(shifted[:-1]):
        raise ContractError('Segment has no supervised next-token positions.')
    return ids, shifted


def audit_packed_rows(rows: Iterable[dict[str, Any]], expected: Iterable[dict[str, Any]], *,
                      pack_size: int, padding_multiple: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Map every packed token/mask segment to its unique frozen source identity."""
    remaining: dict[str, dict[str, Any]] = {}
    for source in expected:
        key = source['packed_signature']
        if key in remaining:
            raise ContractError('Ambiguous identical token/mask segments need explicit backend row IDs; refusing count-only identity.')
        remaining[key] = source
    expected_count = len(remaining)
    if not expected_count:
        raise ContractError('Expected token lineage is empty.')
    lineage: list[dict[str, Any]] = []
    max_segment = total_tokens = total_supervised = pack_count = 0
    for pack_index, row in enumerate(rows):
        ids, mask = _vector(row.get('input_ids')), _vector(row.get('loss_mask'), mask=True)
        starts = row.get('seq_start_id')
        if len(ids) != len(mask) or not isinstance(starts, list) or not starts or any(type(x) is not int for x in starts) or starts[0] != 0 or starts != sorted(set(starts)) or starts[-1] >= len(ids):
            raise ContractError('Malformed packed tokens, masks or segment boundaries.')
        logical = len(ids) - len(starts)
        if logical < 1 or logical > pack_size:
            raise ContractError('Logical pack length exceeds the declared boundary.')
        boundaries = starts + [len(ids)]
        for segment_index, (begin, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
            length = end - begin - 1
            if length < 1 or length % padding_multiple or mask[end - 1] != 0:
                raise ContractError('Segment padding or next-token label boundary is invalid.')
            key = segment_signature(ids[begin:end], mask[begin:end])
            source = remaining.pop(key, None)
            if source is None:
                raise ContractError('Packed segment tokens/mask changed, duplicated, or absent from source lineage.')
            supervised = sum(mask[begin:end - 1])
            if length != source['segment_tokens'] or supervised != source['supervised_tokens'] or supervised <= 0:
                raise ContractError('Packed segment length or supervision disagrees with preflight.')
            lineage.append({'pack_index': pack_index, 'segment_index': segment_index,
                            'source_index': source['source_index'], 'lineage_sha256': source['lineage_sha256'],
                            'packed_signature': key})
            max_segment = max(max_segment, length)
            total_supervised += supervised
        total_tokens += logical
        pack_count += 1
    if remaining or len(lineage) != expected_count:
        raise ContractError('Packing omitted one or more frozen source rows.')
    return {'pack_rows': pack_count, 'source_rows': len(lineage), 'max_segment_tokens': max_segment,
            'logical_tokens': total_tokens, 'supervised_tokens': total_supervised,
            'exact_token_mask_identity': True}, lineage


def _inventory(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): sha256(p) for p in sorted(root.rglob('*'))
            if p.is_file() and p.name != 'manifest.json'}


def _snapshot(root: Path, source: Path, name: str, digest: str) -> None:
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ContractError('Frozen input changed before snapshot.')
    destination = root / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('xb') as stream:
        stream.write(data)


def _validate_dependencies(*, dataset_manifest: Path, dataset_manifest_sha256: str,
                           model_manifest: Path, model_manifest_sha256: str,
                           model_root: Path, backend_manifest: Path, backend_manifest_sha256: str) -> dict[str, Any]:
    from .backend import validate_model_manifest
    from .backend import verify_backend
    checked_json(dataset_manifest, dataset_manifest_sha256)
    dataset = validate_recipe_manifest(dataset_manifest)
    checked_json(model_manifest, model_manifest_sha256)
    validate_model_manifest(model_manifest, model_root=model_root)
    checked_json(backend_manifest, backend_manifest_sha256)
    from .backend import activate_backend
    activate_backend(backend_manifest)
    return dataset


def _runtime(model_root: Path, template: str) -> tuple[Any, Any, dict[str, Any]]:
    from transformers import AutoTokenizer
    from llamafactory.data.template import TEMPLATES
    from llamafactory.train.megatron_bridge.config_builder import ensure_create_sft_dataset_applies_chat_template
    from llamafactory.train.megatron_bridge.dataset_export import _inject_generation_block, get_sft_dataset_kwargs
    from megatron.bridge.training.tokenizers.config import TokenizerConfig
    from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    if template not in TEMPLATES:
        raise ContractError('Explicit registered template is unavailable; native fallback is forbidden.')
    hf = AutoTokenizer.from_pretrained(str(model_root), local_files_only=True, trust_remote_code=False)
    wanted = _inject_generation_block(TEMPLATES[template]._get_jinja_template(hf))
    kwargs = get_sft_dataset_kwargs(tokenizer_path=str(model_root), trust_remote_code=False, template_name=template)
    if kwargs.get('chat_template') != wanted or kwargs.get('use_hf_tokenizer_chat_template') is not True or '{% generation %}' not in wanted or '{% endgeneration %}' not in wanted:
        raise ContractError('Registered generation-aware template differs or assistant masks are unavailable.')
    ensure_create_sft_dataset_applies_chat_template()
    tokenizer = build_tokenizer(TokenizerConfig(tokenizer_type='HuggingFaceTokenizer', tokenizer_model=str(model_root), trust_remote_code=False))
    targets = [tokenizer, getattr(tokenizer, '_tokenizer', None)]
    targets.append(getattr(targets[-1], 'tokenizer', None))
    changed = 0
    for target in targets:
        if target is not None and hasattr(target, 'chat_template'):
            target.chat_template = wanted
            changed += 1
    if not changed:
        raise ContractError('No tokenizer layer exposes the required chat template.')
    hf.chat_template = wanted
    return tokenizer, hf, kwargs


def preflight(*, dataset_manifest: Path, dataset_manifest_sha256: str,
              model_manifest: Path, model_manifest_sha256: str, model_root: Path,
              backend_manifest: Path, backend_manifest_sha256: str, template: str,
              pack_size: int, padding_multiple: int, seed: int, workers: int,
              untruncated_ceiling: int, output_dir: Path) -> dict[str, Any]:
    if type(seed) is not int or workers < 1 or untruncated_ceiling <= pack_size or pack_size < 1 or padding_multiple < 1 or pack_size % padding_multiple:
        raise ContractError('Explicit positive packing/worker settings and a larger audit ceiling are required.')
    if output_dir.exists() or output_dir.resolve().is_relative_to(model_root.resolve()) or output_dir.resolve().is_relative_to(dataset_manifest.parent.resolve()):
        raise ContractError('Preflight output must be new and outside frozen inputs.')
    dataset = _validate_dependencies(dataset_manifest=dataset_manifest, dataset_manifest_sha256=dataset_manifest_sha256,
                model_manifest=model_manifest, model_manifest_sha256=model_manifest_sha256, model_root=model_root,
                backend_manifest=backend_manifest, backend_manifest_sha256=backend_manifest_sha256)
    tokenizer, hf, kwargs = _runtime(model_root, template)
    from megatron.bridge.data.datasets.sft import create_sft_dataset
    output_dir.mkdir(parents=True, exist_ok=False)
    try:
        for source, name, digest in [(dataset_manifest, 'inputs/dataset_manifest.json', dataset_manifest_sha256),
                                    (model_manifest, 'inputs/model_manifest.json', model_manifest_sha256),
                                    (backend_manifest, 'inputs/backend_manifest.json', backend_manifest_sha256),
                                    (dataset_manifest.parent / 'samples.jsonl', 'inputs/samples.jsonl', dataset['files']['samples.jsonl']),
                                    (dataset_manifest.parent / 'lineage.jsonl', 'inputs/lineage.jsonl', dataset['files']['lineage.jsonl'])]:
            _snapshot(output_dir, source, name, digest)
        (output_dir / 'cache').mkdir()
        chat = kwargs.pop('chat_template')
        with (output_dir / 'chat_template.jinja').open('x') as stream:
            stream.write(chat)
        tokenized = create_sft_dataset(path=output_dir / 'inputs/samples.jsonl', tokenizer=tokenizer,
            seq_length=untruncated_ceiling, seed=seed, is_test=True, pad_seq_length_to_mult=1,
            index_mapping_dir=str(output_dir / 'cache'), memmap_workers=workers, **kwargs)
        if len(tokenized) != dataset['rows']:
            raise ContractError('Backend token dataset changed the source row count.')
        seen: set[str] = set()
        maximum = total = 0
        with (output_dir / 'token_lineage.jsonl').open('xb') as audit, (output_dir / 'inputs/samples.jsonl').open() as samples, (output_dir / 'inputs/lineage.jsonl').open() as lineage:
            for index, (raw, source_raw) in enumerate(zip(samples, lineage, strict=True)):
                messages, source = json.loads(raw)['messages'], json.loads(source_raw)
                independent = hf.apply_chat_template(messages, tokenize=True, return_dict=True, return_assistant_tokens_mask=True)
                ids, mask = _vector(independent['input_ids']), _vector(independent['assistant_masks'], mask=True)
                observed = tokenized[index]
                if _vector(observed.get('input_ids')) != ids or _vector(observed.get('loss_mask'), mask=True) != mask:
                    raise ContractError('Backend token IDs/assistant positions disagree with original source messages.')
                if len(ids) >= untruncated_ceiling:
                    raise ContractError('Source reached the audit ceiling; no-truncation proof is inconclusive.')
                padded_ids, shifted = expected_segment(ids, mask, padding_multiple=padding_multiple, pad_id=tokenizer.eod, pack_size=pack_size)
                signature = segment_signature(padded_ids, shifted)
                if signature in seen:
                    raise ContractError('Token-identical source rows lack unique packed identities; refusing count-only matching.')
                seen.add(signature)
                length, supervised = len(padded_ids) - 1, sum(shifted[:-1])
                write = {'source_index': index, 'lineage_sha256': hashlib.sha256(canonical(source)).hexdigest(),
                         'record_sha256': source['record_sha256'], 'raw_tokens': len(ids), 'segment_tokens': length,
                         'supervised_tokens': supervised, 'raw_token_mask_sha256': segment_signature(ids, mask),
                         'packed_signature': signature}
                audit.write(canonical(write) + b'\n')
                maximum, total = max(maximum, length), total + supervised
        _validate_dependencies(dataset_manifest=dataset_manifest, dataset_manifest_sha256=dataset_manifest_sha256,
                model_manifest=model_manifest, model_manifest_sha256=model_manifest_sha256, model_root=model_root,
                backend_manifest=backend_manifest, backend_manifest_sha256=backend_manifest_sha256)
        result = {'schema_version': 'diagvul.training-token-preflight.v1', 'status': 'completed',
                  'recipe': dataset['recipe'], 'split': 'train', 'rows': dataset['rows'],
                  'dataset_manifest_sha256': dataset_manifest_sha256, 'model_manifest_sha256': model_manifest_sha256,
                  'backend_manifest_sha256': backend_manifest_sha256,
                  'packing': {'pack_size': pack_size, 'padding_multiple': padding_multiple, 'seed': seed,
                              'template': template, 'workers': workers, 'untruncated_ceiling': untruncated_ceiling,
                              'packing_algorithm': 'first_fit_shuffle'},
                  'template_sha256': hashlib.sha256(chat.encode()).hexdigest(),
                  'tokenizer': {'model_manifest_sha256': model_manifest_sha256, 'eod_token_id': tokenizer.eod,
                                'eos_token_id': tokenizer.eos_id, 'trust_remote_code': False},
                  'max_segment_tokens': maximum, 'supervised_tokens': total,
                  'producer_sha256': sha256(Path(__file__)), 'files': _inventory(output_dir)}
        write_json(output_dir / 'manifest.json', result)
        return result
    except Exception as exc:
        write_json(output_dir / 'failure.json', {'status': 'failed', 'error_type': type(exc).__name__})
        raise


def _validate_token_preflight(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_bytes())
    if result.get('schema_version') != 'diagvul.training-token-preflight.v1' or result.get('status') != 'completed' or result.get('split') != 'train' or (path.parent / 'failure.json').exists():
        raise ContractError('Completed training token preflight required.')
    validate_files(path.parent, result.get('files'))
    for field, filename in [('dataset_manifest_sha256', 'inputs/dataset_manifest.json'), ('model_manifest_sha256', 'inputs/model_manifest.json'), ('backend_manifest_sha256', 'inputs/backend_manifest.json'), ('template_sha256', 'chat_template.jinja')]:
        if result.get(field) != result['files'].get(filename):
            raise ContractError('Token preflight input binding mismatch.')
    return result


def _parquet_rows(path: Path) -> Iterable[dict[str, Any]]:
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(path).iter_batches(batch_size=4, columns=['input_ids', 'loss_mask', 'seq_start_id']):
        yield from batch.to_pylist()


def pack(*, preflight_manifest: Path, preflight_manifest_sha256: str, dataset_manifest: Path,
         model_manifest: Path, model_root: Path, backend_manifest: Path, output_dir: Path) -> dict[str, Any]:
    checked_json(preflight_manifest, preflight_manifest_sha256)
    prior = _validate_token_preflight(preflight_manifest)
    dataset = _validate_dependencies(dataset_manifest=dataset_manifest, dataset_manifest_sha256=prior['dataset_manifest_sha256'],
                model_manifest=model_manifest, model_manifest_sha256=prior['model_manifest_sha256'], model_root=model_root,
                backend_manifest=backend_manifest, backend_manifest_sha256=prior['backend_manifest_sha256'])
    if output_dir.exists() or any(output_dir.resolve().is_relative_to(p.resolve()) for p in [model_root, dataset_manifest.parent, preflight_manifest.parent]):
        raise ContractError('Packing output must be new and outside immutable inputs.')
    config = prior['packing']
    tokenizer, _, kwargs = _runtime(model_root, config['template'])
    if hashlib.sha256(kwargs['chat_template'].encode()).hexdigest() != prior['template_sha256']:
        raise ContractError('Packing template differs from token preflight.')
    from megatron.bridge.data.datasets.packed_sequence import prepare_packed_sequence_data
    import numpy as np
    output_dir.mkdir(parents=True, exist_ok=False)
    try:
        for source, name, digest in [(preflight_manifest, 'inputs/preflight_manifest.json', preflight_manifest_sha256),
                (preflight_manifest.parent / 'token_lineage.jsonl', 'inputs/token_lineage.jsonl', prior['files']['token_lineage.jsonl']),
                (dataset_manifest, 'inputs/dataset_manifest.json', prior['dataset_manifest_sha256']),
                (model_manifest, 'inputs/model_manifest.json', prior['model_manifest_sha256']),
                (backend_manifest, 'inputs/backend_manifest.json', prior['backend_manifest_sha256']),
                (dataset_manifest.parent / 'samples.jsonl', 'inputs/samples.jsonl', dataset['files']['samples.jsonl'])]:
            _snapshot(output_dir, source, name, digest)
        (output_dir / 'cache').mkdir()
        kwargs['index_mapping_dir'] = str(output_dir / 'cache')
        kwargs['memmap_workers'] = config['workers']
        np.random.seed(config['seed'])
        parquet_path, metadata_path = output_dir / 'training.parquet', output_dir / 'metadata.json'
        prepare_packed_sequence_data(input_path=output_dir / 'inputs/samples.jsonl', output_path=parquet_path,
            output_metadata_path=metadata_path, packed_sequence_size=config['pack_size'], tokenizer=tokenizer,
            max_seq_length=config['pack_size'], seed=config['seed'], packing_algorithm=config['packing_algorithm'],
            dataset_kwargs=kwargs, pad_seq_to_mult=config['padding_multiple'], num_tokenizer_workers=config['workers'])
        with (output_dir / 'inputs/token_lineage.jsonl').open() as stream:
            audit, lineage = audit_packed_rows(_parquet_rows(parquet_path), (json.loads(raw) for raw in stream),
                pack_size=config['pack_size'], padding_multiple=config['padding_multiple'])
        metadata = json.loads(metadata_path.read_bytes())
        if not isinstance(metadata, list) or len(metadata) != 1 or metadata[0].get('pack_size') != config['pack_size'] or metadata[0].get('dataset_max_seqlen') != prior['max_segment_tokens'] or audit['max_segment_tokens'] != prior['max_segment_tokens'] or audit['source_rows'] != dataset['rows'] or audit['supervised_tokens'] != prior['supervised_tokens']:
            raise ContractError('Packing metadata, source identity or lengths disagree with preflight.')
        with (output_dir / 'packed_lineage.jsonl').open('xb') as stream:
            for row in lineage:
                stream.write(canonical(row) + b'\n')
        write_json(output_dir / 'audit.json', audit)
        _validate_dependencies(dataset_manifest=dataset_manifest, dataset_manifest_sha256=prior['dataset_manifest_sha256'],
                model_manifest=model_manifest, model_manifest_sha256=prior['model_manifest_sha256'], model_root=model_root,
                backend_manifest=backend_manifest, backend_manifest_sha256=prior['backend_manifest_sha256'])
        _validate_token_preflight(preflight_manifest)
        result = {'schema_version': 'diagvul.packed-training.v1', 'status': 'completed',
                  **{key: prior[key] for key in ('recipe', 'split', 'rows', 'dataset_manifest_sha256', 'model_manifest_sha256', 'backend_manifest_sha256', 'packing', 'template_sha256', 'tokenizer')},
                  'preflight_manifest_sha256': preflight_manifest_sha256,
                  'artifacts': {'train_parquet': 'training.parquet', 'metadata': 'metadata.json',
                                'lineage': 'packed_lineage.jsonl', 'audit': 'audit.json'},
                  'producer_sha256': sha256(Path(__file__)), 'files': _inventory(output_dir)}
        write_json(output_dir / 'manifest.json', result)
        return result
    except Exception as exc:
        write_json(output_dir / 'failure.json', {'status': 'failed', 'error_type': type(exc).__name__})
        raise


def validate_packed_manifest(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_bytes())
    if result.get('schema_version') != 'diagvul.packed-training.v1' or result.get('status') != 'completed' or result.get('split') != 'train' or (path.parent / 'failure.json').exists():
        raise ContractError('Completed packed training manifest required.')
    validate_files(path.parent, result.get('files'))
    expected = {'train_parquet': 'training.parquet', 'metadata': 'metadata.json', 'lineage': 'packed_lineage.jsonl', 'audit': 'audit.json'}
    if result.get('artifacts') != expected or any(name not in result['files'] for name in expected.values()):
        raise ContractError('Packed artifact path contract differs.')
    for field, filename in [('dataset_manifest_sha256', 'inputs/dataset_manifest.json'), ('model_manifest_sha256', 'inputs/model_manifest.json'), ('backend_manifest_sha256', 'inputs/backend_manifest.json'), ('preflight_manifest_sha256', 'inputs/preflight_manifest.json')]:
        if result.get(field) != result['files'].get(filename):
            raise ContractError('Packed input binding mismatch.')
    prior = json.loads((path.parent / 'inputs/preflight_manifest.json').read_bytes())
    if prior.get('schema_version') != 'diagvul.training-token-preflight.v1' or prior.get('status') != 'completed' or prior.get('files', {}).get('token_lineage.jsonl') != result['files'].get('inputs/token_lineage.jsonl'):
        raise ContractError('Packed source token lineage is not bound to a completed preflight.')
    for key in ('recipe', 'split', 'rows', 'dataset_manifest_sha256', 'model_manifest_sha256', 'backend_manifest_sha256', 'packing', 'template_sha256', 'tokenizer'):
        if result.get(key) != prior.get(key):
            raise ContractError('Packed contract differs from preflight.')
    with (path.parent / 'inputs/token_lineage.jsonl').open() as stream:
        audit, lineage = audit_packed_rows(_parquet_rows(path.parent / expected['train_parquet']), (json.loads(raw) for raw in stream),
            pack_size=result['packing']['pack_size'], padding_multiple=result['packing']['padding_multiple'])
    with (path.parent / expected['lineage']).open() as stream:
        saved = [json.loads(raw) for raw in stream]
    if audit != json.loads((path.parent / expected['audit']).read_bytes()) or saved != lineage or audit['source_rows'] != result['rows']:
        raise ContractError('Saved packed audit/lineage differs from current exact identity audit.')
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    pre = commands.add_parser('preflight')
    run = commands.add_parser('pack')
    for command in (pre, run):
        for name in ('dataset-manifest', 'model-manifest', 'model-root', 'backend-manifest', 'output-dir'):
            command.add_argument('--' + name, type=Path, required=True)
    for name in ('dataset-manifest', 'model-manifest', 'backend-manifest'):
        pre.add_argument('--' + name + '-sha256', required=True)
    pre.add_argument('--template', required=True)
    for name in ('pack-size', 'padding-multiple', 'seed', 'workers', 'untruncated-ceiling'):
        pre.add_argument('--' + name, type=int, required=True)
    run.add_argument('--preflight-manifest', type=Path, required=True)
    run.add_argument('--preflight-manifest-sha256', required=True)
    args = vars(parser.parse_args(argv))
    action = args.pop('action')
    result = preflight(**args) if action == 'preflight' else pack(**args)
    print(json.dumps({'status': result['status'], 'schema_version': result['schema_version'], 'rows': result['rows']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
