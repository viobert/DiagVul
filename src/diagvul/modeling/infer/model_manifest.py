"""Freeze an explicit local model snapshot before training or inference."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


METADATA_FILES = frozenset({'config.json', 'configuration.json', 'generation_config.json',
                            'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
                            'added_tokens.json', 'vocab.json', 'vocab.txt', 'merges.txt',
                            'tokenizer.model', 'chat_template.jinja', 'model.safetensors.index.json'})


def create_manifest(root: Path, *, model_id: str, revision: str, source: str) -> dict:
    root = root.resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    if not all(isinstance(v, str) and v.strip() for v in (model_id, revision, source)):
        raise ValueError('Model identity, immutable revision, and acquisition source are required')
    if revision.lower() in {'main', 'master', 'latest'}:
        raise ValueError('Use an immutable model revision, not a moving branch')
    paths = sorted(p for p in root.iterdir()
                   if p.name in METADATA_FILES or p.name.endswith('.safetensors'))
    names = {p.name for p in paths}
    if 'config.json' not in names or not names.intersection({'tokenizer.json', 'tokenizer.model'}):
        raise ValueError('Model snapshot requires config and tokenizer files')
    if not any(p.name.endswith('.safetensors') for p in paths):
        raise ValueError('Model snapshot requires safetensors weights')
    records = []
    for path in paths:
        if not path.is_file() or path.is_symlink():
            raise ValueError(f'Model manifest only accepts regular local files: {path.name}')
        before = path.stat()
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(block)
        after = path.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
            raise ValueError(f'Model file changed while hashing: {path.name}')
        records.append({'path': path.name, 'size': after.st_size, 'sha256': digest.hexdigest()})
    if 'model.safetensors.index.json' in names:
        index = json.loads((root / 'model.safetensors.index.json').read_text())
        weights = index.get('weight_map')
        if not isinstance(weights, dict) or not weights or set(weights.values()) - names:
            raise ValueError('Model weight index refers to missing shards')
    return {'schema_version': 'diagvul.model-manifest.v1', 'model_id': model_id, 'source': source,
            'source_revisions': {'weights_config_and_tokenizer': revision}, 'files': records}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-root', type=Path, required=True)
    parser.add_argument('--model-id', required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--source', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = create_manifest(args.model_root, model_id=args.model_id, revision=args.revision, source=args.source)
    payload = (json.dumps(result, indent=2, ensure_ascii=False) + '\n').encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as handle:
        handle.write(payload)
    print(json.dumps({'path': str(args.output), 'sha256': hashlib.sha256(payload).hexdigest(),
                      'files': len(result['files'])}))


if __name__ == '__main__':
    main()
