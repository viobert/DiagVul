"""Build and verify an explicit quality revision without changing its parent.

Builds a separate immutable revision from an explicitly reviewed exclusion ledger.
This module never installs over a stable path or deletes its parent dataset.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

from datasets import DatasetDict, load_from_disk

from diagvul.split.validation import (
    SPLITS,
    dataset_counts,
    validate_round_trip,
)
from diagvul.common.io import require_new_outputs, _install_no_replace


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path: Path) -> str:
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def dump(path: Path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def active_files(root: Path) -> list[Path]:
    require(not root.is_symlink(), f'Symlink dataset root: {root}')
    declared = json.loads((root / 'dataset_dict.json').read_text())
    require(set(declared['splits']) == set(SPLITS), 'Expected train/valid/test')
    paths = [root / 'dataset_dict.json']
    for split in SPLITS:
        require(not (root / split).is_symlink(), 'Symlink split directory')
        paths.extend([root / split / 'state.json', root / split / 'dataset_info.json'])
        state = json.loads((root / split / 'state.json').read_text())
        for entry in state['_data_files']:
            name = entry['filename']
            require(Path(name).name == name and name.endswith('.arrow'), 'Unsafe shard name')
            paths.append(root / split / name)
    require(len(paths) == len(set(paths)), 'Duplicate active artifact path')
    for path in paths:
        require(path.is_file() and not path.is_symlink(), f'Invalid artifact: {path}')
    return sorted(paths, key=lambda p: p.relative_to(root).as_posix())


def artifact(root: Path) -> tuple[dict, dict]:
    digest = hashlib.sha256()
    files = {}
    for path in active_files(root):
        relative, size = path.relative_to(root).as_posix(), path.stat().st_size
        digest.update(relative.encode())
        digest.update(b'\0' + str(size).encode() + b'\0')
        file_hash = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(chunk)
                file_hash.update(chunk)
        files[relative] = {'bytes': size, 'sha256': file_hash.hexdigest()}
    return {'sha256': digest.hexdigest(), 'file_count': len(files),
            'bytes': sum(v['bytes'] for v in files.values())}, files


def select_exclusions(dataset: DatasetDict, exclusions: list[dict]) -> set[int]:
    wanted = {r['id']: r for r in exclusions}
    require(bool(wanted) and len(wanted) == len(exclusions), 'Empty or duplicate exclusion IDs')
    observed, sources, found = set(), set(), set()
    for split in SPLITS:
        part = dataset[split]
        for index, (sample_id, source_id) in enumerate(zip(part['id'], part['source_id'], strict=True)):
            require(sample_id not in observed and source_id not in sources, 'Duplicate source identity')
            observed.add(sample_id)
            sources.add(source_id)
            if sample_id not in wanted:
                continue
            row, item = part[index], wanted[sample_id]
            require(split == row['split'] == item['split'], f'Split mismatch: {sample_id}')
            require(type(row['label']) is bool and row['label'] == item['label'], f'Label mismatch: {sample_id}')
            require(source_id == item['source_id'], f'Source mismatch: {sample_id}')
            require(hashlib.sha256(row['code'].encode()).hexdigest() == item['code_sha256'], f'Code mismatch: {sample_id}')
            found.add(sample_id)
    require(found == set(wanted), f'Missing exclusions: {set(wanted) - found}')
    return found


def source_counts(dataset: DatasetDict) -> dict:
    result = {}
    for split, part in dataset.items():
        counts = Counter((sid.split('/', 1)[0], bool(label))
                         for sid, label in zip(part['source_id'], part['label'], strict=True))
        result[split] = {name: {'rows': counts[name, True] + counts[name, False],
                               'vul': counts[name, True], 'nonvul': counts[name, False]}
                         for name in sorted({key[0] for key in counts})}
    names = sorted({name for group in result.values() for name in group})
    result['all'] = {name: {key: sum(result[split].get(name, {}).get(key, 0) for split in SPLITS)
                            for key in ('rows', 'vul', 'nonvul')} for name in names}
    return result


def build(input_path: Path, output_path: Path, contract_path: Path, *, contract_sha256: str):
    final_path = output_path.absolute()
    output_path = final_path.with_name(final_path.name + '.staging')
    require_new_outputs(final_path, output_path, input_paths=[input_path, contract_path])
    require(sha(contract_path) == contract_sha256, 'Exclusion contract SHA-256 mismatch')
    contract = json.loads(contract_path.read_text())
    require(contract['schema_version'] == 'diagvul.release_quality_exclusions.v1', 'Unexpected contract')
    source = load_from_disk(str(input_path))
    require(isinstance(source, DatasetDict), 'Input must be a DatasetDict')
    parent_artifact, parent_files = artifact(input_path)
    inactive = [p.relative_to(input_path).as_posix() for p in input_path.rglob('*.arrow')
                if p.relative_to(input_path).as_posix() not in parent_files]
    parent_manifest_hash = sha(input_path / 'release_manifest.json')
    parent_manifest = json.loads((input_path / 'release_manifest.json').read_text())
    parent_summary = json.loads((input_path / 'summary.json').read_text())
    require(parent_manifest['status'] == 'complete', 'Parent release is incomplete')
    require(parent_manifest['output_dataset_artifact'] == parent_artifact, 'Parent artifact mismatch')
    require(parent_artifact['sha256'] == contract['parent_dataset_sha256'], 'Wrong parent version')
    require({'summary.json', 'change_ledger.jsonl'} <= set(parent_manifest['artifacts_sha256']),
            'Parent manifest does not bind required provenance')
    for name, expected in parent_manifest['artifacts_sha256'].items():
        relative = Path(name)
        require(not relative.is_absolute() and '..' not in relative.parts, 'Unsafe parent metadata path')
        metadata = input_path / relative
        require(metadata.is_file() and not metadata.is_symlink() and metadata.resolve().is_relative_to(input_path.resolve()), 'Invalid parent metadata artifact')
        require(sha(metadata) == expected, f'Parent metadata mismatch: {name}')
    before = dataset_counts(source)
    require(before['rows'] == contract['parent_rows'], 'Parent count mismatch')
    require(all(before[k] == parent_summary['output'][k] for k in before), 'Parent summary counts mismatch')
    exclusions = contract['exclusions']
    deleted = select_exclusions(source, exclusions)
    output_path.mkdir(parents=True)
    # Copy unmodified splits byte for byte, preserving frozen evaluation identities.
    (output_path / 'dataset_dict.json').write_bytes((input_path / 'dataset_dict.json').read_bytes())
    for split in SPLITS:
        part = source[split]
        indices = [i for i, sid in enumerate(part['id']) if sid not in deleted]
        if len(indices) == len(part):
            (output_path / split).mkdir()
            for path in active_files(input_path):
                if path.parent.name == split:
                    shutil.copyfile(path, output_path / split / path.name)
        else:
            part.select(indices).save_to_disk(str(output_path / split), max_shard_size='128MB')
    loaded = load_from_disk(str(output_path))
    validate_round_trip(source=source, output=loaded, deleted_ids=deleted)
    after = dataset_counts(loaded)
    require(after['rows'] == before['rows'] - len(deleted), 'Deletion count mismatch')
    output_artifact, output_files = artifact(output_path)
    unchanged_splits = [split for split in SPLITS if all(
        output_files.get(name) == meta for name, meta in parent_files.items() if name.startswith(split + '/'))]
    metadata_dir = output_path / 'provenance' / 'parent_release_v2'
    metadata_dir.mkdir(parents=True)
    for name in ('release_manifest.json', 'summary.json', 'change_ledger.jsonl'):
        shutil.copyfile(input_path / name, metadata_dir / name)
    shutil.copyfile(contract_path, output_path / 'exclusions.json')
    ledger = [{**entry, 'action': 'remove_confirmed_incomplete_primary_code'} for entry in exclusions]
    with (output_path / 'change_ledger.jsonl').open('x') as stream:
        for row in ledger:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    validation = {'exact_exclusion_identity_checked': True, 'retained_rows_all_fields_equal': True,
                  'schema_and_order_preserved': True, 'unchanged_splits_byte_identical': unchanged_splits,
                  'round_trip_verified_rows': after['rows'], 'not_a_zero_damage_certificate': True}
    summary = {'schema_version': 'diagvul.release_quality_patch_summary.v1',
               'release_version': contract['release_version'], 'created_at_utc': datetime.now(timezone.utc).isoformat(),
               'input': {'dataset': str(input_path.resolve()), 'dataset_artifact': parent_artifact,
                         'inactive_arrow_files_not_published': sorted(inactive), **before},
               'output': {'dataset': str(final_path.resolve()), 'dataset_artifact': output_artifact, **after},
               'by_source': source_counts(loaded),
               'changes': {'removed_rows': len(deleted), 'removed_ids': sorted(deleted),
                           'removed_by_split': dict(Counter(r['split'] for r in exclusions)),
                           'removed_by_source': dict(Counter(r['source_id'].split('/', 1)[0] for r in exclusions)),
                           'change_ledger_sha256': sha(output_path / 'change_ledger.jsonl')},
               'policy': {'scope': 'Only explicitly approved primary-code exclusions', 'resplit': False,
                          'relabel': False, 'paired_cascade': False, 'full_parent_dataset_archive': False,
                          'stable_read_path': False},
               'validation': validation}
    dump(output_path / 'summary.json', summary)
    all_files = {p.relative_to(output_path).as_posix(): {'bytes': p.stat().st_size, 'sha256': sha(p)}
                 for p in sorted(output_path.rglob('*')) if p.is_file()}
    manifest = {'schema_version': 'diagvul.release_quality_patch.v1', 'status': 'complete',
                'release_version': contract['release_version'], 'parent_dataset_artifact': parent_artifact,
                'parent_release_manifest_sha256': parent_manifest_hash,
                'output_dataset_artifact': output_artifact, 'files': all_files,
                'validation': validation, 'builder_sha256': sha(Path(__file__))}
    require(artifact(input_path) == (parent_artifact, parent_files), 'Parent input changed during build')
    require(artifact(output_path) == (output_artifact, output_files), 'Output changed during build')
    require(sha(contract_path) == contract_sha256, 'Exclusion contract changed during build')
    require(sha(input_path / 'release_manifest.json') == parent_manifest_hash, 'Parent manifest changed during build')
    for name, expected in parent_manifest['artifacts_sha256'].items():
        require(sha(input_path / name) == expected, f'Parent metadata changed during build: {name}')
    for name in ('release_manifest.json', 'summary.json', 'change_ledger.jsonl'):
        expected = parent_manifest_hash if name == 'release_manifest.json' else parent_manifest['artifacts_sha256'][name]
        require(sha(metadata_dir / name) == expected, f'Copied parent provenance mismatch: {name}')
    dump(output_path / 'release_manifest.json', manifest)
    _install_no_replace(output_path, final_path)
    print(json.dumps({'output': summary['output'], 'changes': summary['changes'], 'validation': validation}, ensure_ascii=False, indent=2))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--contract', type=Path, required=True)
    parser.add_argument('--contract-sha256', required=True)
    args = parser.parse_args()
    build(args.input, args.output, args.contract, contract_sha256=args.contract_sha256)
