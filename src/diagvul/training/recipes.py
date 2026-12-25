"""Frozen Rich, single-issue Schema and Semantic Binary supervision recipes.

Historical target ordering and compact JSON serialization are preserved. Artifact
publication requires an explicit source lock and never admits a test split.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

PLACEHOLDER = "{line_numbered_code}"
ALLOWED_LINE_ROLES = {"root_cause", "sink", "context"}
CWE_PATTERN = re.compile(r"^CWE-[1-9][0-9]*$")
RISK_SURFACE_PATTERN = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")
RECIPES = {"rich", "schema", "binary"}

class ContractError(ValueError):
    """A frozen input or artifact violates its declared contract."""

def require_nonempty_string(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{location} must be a non-empty string")
    return value

def require_list(value: Any, location: str) -> list[Any]:
    if not isinstance(value, list):
        raise ContractError(f"{location} must be a list")
    return value

def require_line_list(value: Any, line_count: int, location: str) -> list[int]:
    lines = require_list(value, location)
    for index, line in enumerate(lines):
        if not isinstance(line, int) or isinstance(line, bool):
            raise ContractError(f"{location}[{index}] must be an integer")
        if line < 1 or line > line_count:
            raise ContractError(f"{location}[{index}]={line} is outside source lines 1..{line_count}")
    return list(lines)

def number_code(code: Any, location: str) -> tuple[str, int]:
    source = require_nonempty_string(code, location)
    lines = source.splitlines()
    if not lines:
        raise ContractError(f"{location} must contain at least one source line")
    return "\n".join(f"{line_number} | {line}" for line_number, line in enumerate(lines, 1)), len(lines)

def render_user_prompt(template: str, numbered_code: str) -> str:
    if template.count(PLACEHOLDER) != 1:
        raise ContractError(f"user prompt must contain exactly one {PLACEHOLDER!r} placeholder")
    return template.replace(PLACEHOLDER, numbered_code)

def _evidence(issue: dict, count: int, location: str, *, reasons: bool) -> tuple[list[int], list[dict]]:
    """One line number per position, with all distinct role assignments retained."""
    primary = require_line_list(issue.get("primary_lines"), count, f"{location}.primary_lines")
    supporting = require_line_list(issue.get("supporting_lines"), count, f"{location}.supporting_lines")
    if len(set(primary)) != len(primary) or len(set(supporting)) != len(supporting):
        raise ContractError(f"{location} repeats a line within a list")
    lines = list(dict.fromkeys(primary + supporting))
    if not lines:
        raise ContractError(f"{location} must provide at least one primary or supporting line")
    by_line: dict[int, dict[str, dict]] = {line: {} for line in lines}
    for index, item in enumerate(require_list(issue.get("line_localization"), location)):
        key = f"{location}.line_localization[{index}]"
        if not isinstance(item, dict):
            raise ContractError(f"{key} must be an object")
        line = require_line_list([item.get("line")], count, key)[0]
        role = item.get("role")
        if line not in by_line or not isinstance(role, str) or role not in ALLOWED_LINE_ROLES:
            raise ContractError(f"{key} has an unlisted line or invalid role")
        if role in by_line[line]:
            raise ContractError(f"{key} repeats a line and role")
        entry = {"line": line, "role": role}
        if reasons:
            entry["reason"] = require_nonempty_string(item.get("reason"), f"{key}.reason")
        by_line[line][role] = entry
    shared = set(primary).intersection(supporting)
    for line, roles in by_line.items():
        if not roles or (line in shared and len(roles) < 2):
            raise ContractError(f"{location} has incomplete localization roles for line {line}")
    return lines, [entry for roles in by_line.values() for entry in roles.values()]


def build_vul_target(info_vul: Any, line_count: int, location: str) -> dict[str, Any]:
    source_issues = require_list(info_vul, f"{location}.info_vul")
    if not source_issues:
        raise ContractError(f"{location}.info_vul must contain at least one issue for a VUL row")
    if len(source_issues) > 8:
        raise ContractError(f"{location}.info_vul contains {len(source_issues)} issues; maximum is 8")

    issues: list[dict[str, Any]] = []
    for issue_index, source_issue in enumerate(source_issues):
        issue_location = f"{location}.info_vul[{issue_index}]"
        if not isinstance(source_issue, dict):
            raise ContractError(f"{issue_location} must be an object")

        lines, line_evidence = _evidence(source_issue, line_count, issue_location, reasons=True)
        cwe_ids = require_list(source_issue.get("cwe_id"), f"{issue_location}.cwe_id")
        if not cwe_ids:
            raise ContractError(f"{issue_location}.cwe_id must contain at least one identifier")
        if len(cwe_ids) != len(set(cwe_ids)):
            raise ContractError(f"{issue_location}.cwe_id must not contain duplicates")
        for cwe_index, cwe_id in enumerate(cwe_ids):
            if not isinstance(cwe_id, str) or not CWE_PATTERN.fullmatch(cwe_id):
                raise ContractError(f"{issue_location}.cwe_id[{cwe_index}] is not a valid CWE identifier")

        issues.append(
            {
                "lines": lines,
                "line_evidence": line_evidence,
                "cwe": {
                    "ids": list(cwe_ids),
                    "evidence": require_nonempty_string(
                        source_issue.get("cwe_evidence_summary"), f"{issue_location}.cwe_evidence_summary"
                    ),
                },
                "reason": require_nonempty_string(
                    source_issue.get("reason_summary"), f"{issue_location}.reason_summary"
                ),
            }
        )

    return {"vulnerability": "VUL", "issues": issues}

def build_novul_target(info_nonvul: Any, line_count: int, location: str) -> dict[str, Any]:
    source_evidence = require_list(info_nonvul, f"{location}.info_nonvul")
    nonvul_evidence: list[dict[str, Any]] = []
    for evidence_index, source_item in enumerate(source_evidence):
        item_location = f"{location}.info_nonvul[{evidence_index}]"
        if not isinstance(source_item, dict):
            raise ContractError(f"{item_location} must be an object")
        risk_surface = require_nonempty_string(source_item.get("risk_surface"), f"{item_location}.risk_surface")
        if not RISK_SURFACE_PATTERN.fullmatch(risk_surface):
            raise ContractError(f"{item_location}.risk_surface is not lowercase snake_case: {risk_surface!r}")
        nonvul_evidence.append(
            {
                "operation_lines": require_line_list(
                    source_item.get("operation_lines"), line_count, f"{item_location}.operation_lines"
                ),
                "risk_surface": risk_surface,
                "safety_basis": require_nonempty_string(
                    source_item.get("safety_basis"), f"{item_location}.safety_basis"
                ),
                "reason": require_nonempty_string(
                    source_item.get("reason_summary"), f"{item_location}.reason_summary"
                ),
            }
        )
    return {"vulnerability": "NOVUL", "nonvul_evidence": nonvul_evidence}

def ensure_no_null(value: Any, location: str) -> None:
    if value is None:
        raise ContractError(f"{location} must not contain null")
    if isinstance(value, dict):
        for key, child in value.items():
            ensure_no_null(child, f"{location}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            ensure_no_null(child, f"{location}[{index}]")

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')


def write_json(path: Path, value: Any) -> None:
    with path.open('xb') as stream:
        stream.write(canonical(value) + b'\n')


def checked_json(path: Path, expected_sha256: str) -> dict[str, Any]:
    if not re.fullmatch('[a-f0-9]{64}', expected_sha256):
        raise ContractError('An explicit SHA-256 digest is required.')
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ContractError('Input manifest SHA-256 mismatch.')
    result = json.loads(payload)
    if not isinstance(result, dict):
        raise ContractError('Manifest must be an object.')
    return result


def validate_files(root: Path, files: dict[str, str]) -> None:
    root = root.resolve(strict=True)
    if not isinstance(files, dict) or not files:
        raise ContractError('Nonempty artifact hash inventory is required.')
    for name, digest in files.items():
        rel = Path(name)
        if rel.is_absolute() or '..' in rel.parts or rel.as_posix() != name:
            raise ContractError('Artifact paths must be canonical relative paths.')
        path = root / rel
        if path.is_symlink() or not path.resolve(strict=True).is_relative_to(root) or not path.is_file():
            raise ContractError('Artifact must be a regular internal file.')
        if not isinstance(digest, str) or not re.fullmatch('[a-f0-9]{64}', digest) or sha256(path) != digest:
            raise ContractError(f'Artifact SHA-256 mismatch: {name}')


def freeze_source(dataset_path: Path, output: Path) -> dict[str, Any]:
    """Hash a local DatasetDict before recipe selection; output stays outside it."""
    from datasets import DatasetDict, load_from_disk
    root = dataset_path.resolve(strict=True)
    if output.resolve().is_relative_to(root):
        raise ContractError('Source lock must be outside the immutable dataset.')
    if output.exists():
        raise FileExistsError(output)
    data = load_from_disk(str(root))
    if not isinstance(data, DatasetDict):
        raise ContractError('Recipes require a frozen DatasetDict with explicit split boundaries.')
    paths = sorted(root.rglob('*'))
    if any(p.is_symlink() for p in paths):
        raise ContractError('Source snapshots cannot contain symlinks.')
    manifest = {'schema_version': 'diagvul.training-source.v1', 'status': 'completed',
                'splits': {name: {'rows': len(rows), 'fingerprint': rows._fingerprint}
                           for name, rows in data.items()},
                'files': {p.relative_to(root).as_posix(): sha256(p) for p in paths if p.is_file()}}
    write_json(output, manifest)
    return manifest


def _prompt(path: Path, digest: str) -> str:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ContractError('Prompt SHA-256 mismatch.')
    # The recovered recipes remove exactly one terminal LF, not arbitrary space.
    text = raw.decode('utf-8')
    return require_nonempty_string(text[:-1] if text.endswith('\n') else text, 'prompt')


def build_record(row: dict[str, Any], *, recipe: str, system: str, user: str,
                 split: str, source_index: int) -> tuple[dict[str, Any], dict[str, Any]]:
    if recipe not in RECIPES or split not in {'train', 'valid', 'validation'}:
        raise ContractError('Unknown recipe or forbidden test split.')
    if row.get('split') != split or type(row.get('label')) is not bool:
        raise ContractError('Row split and boolean label must match the declared boundary.')
    row_id = row.get('id')
    if type(row_id) not in {str, int} or isinstance(row_id, str) and not row_id.strip():
        raise ContractError('Row ID must be a nonempty string or integer.')
    for field in ('source_id', 'source_split'):
        require_nonempty_string(row.get(field), field)
    if not isinstance(row.get('project'), str):
        raise ContractError('Project lineage must be a string.')
    code = require_nonempty_string(row.get('code'), 'code')
    numbered, count = number_code(code, 'code')
    label = 'VUL' if row['label'] else 'NOVUL'
    selection: dict[str, Any] = {}
    if recipe == 'binary':
        if user.count('{code}') != 1 or '{{code}}' in user:
            raise ContractError('Binary user prompt requires exactly one {code}.')
        user_text, assistant = user.replace('{code}', code), label
    else:
        user_text = render_user_prompt(user, numbered)
        if recipe == 'rich':
            target = build_vul_target(row.get('info_vul'), count, 'row') if row['label'] else build_novul_target(row.get('info_nonvul'), count, 'row')
        elif row['label']:
            issues = require_list(row.get('info_vul'), 'info_vul')
            if not issues:
                raise ContractError('Schema VUL rows require at least one issue.')
            issue = issues[0]
            if not isinstance(issue, dict):
                raise ContractError('Selected issue must be an object.')
            lines, _ = _evidence(issue, count, 'selected issue', reasons=False)
            cwes = require_list(issue.get('cwe_id'), 'cwe_id')
            if not cwes or any(not isinstance(cwe, str) or not CWE_PATTERN.fullmatch(cwe) for cwe in cwes) or len(cwes) != len(set(cwes)):
                raise ContractError('CWE IDs must be distinct valid identifiers.')
            target = {'vulnerability': label, 'issues': [{'lines': lines, 'cwe': [cwes[0]]}]}
            selection = {'selected_issue_id': issue.get('issue_id'), 'source_issue_count': len(issues),
                         'discarded_issue_count': len(issues) - 1, 'selected_cwe': cwes[0]}
        else:
            if require_list(row.get('info_vul'), 'info_vul'):
                raise ContractError('Schema NOVUL rows must have no vulnerability issues.')
            target = {'vulnerability': label, 'issues': []}
        ensure_no_null(target, 'target')
        assistant = canonical(target).decode()
    record = {'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user_text},
                           {'role': 'assistant', 'content': assistant}]}
    lineage = {'source_index': source_index, 'id': row_id,
               **{key: row[key] for key in ('source_id', 'source_split', 'split', 'project')},
               'label': label, 'code_sha256': hashlib.sha256(code.encode()).hexdigest(),
               'record_sha256': hashlib.sha256(canonical(record)).hexdigest(), **selection}
    return record, lineage


def prepare_recipe(*, dataset_path: Path, source_manifest: Path, source_manifest_sha256: str,
                   split: str, recipe: str, system_prompt: Path, system_prompt_sha256: str,
                   user_prompt: Path, user_prompt_sha256: str, output_dir: Path,
                   inference_prompt: Path | None = None, inference_prompt_sha256: str | None = None) -> dict[str, Any]:
    from datasets import DatasetDict, load_from_disk
    if split not in {'train', 'valid', 'validation'} or recipe not in RECIPES:
        raise ContractError('Only declared non-test splits and known recipes are accepted.')
    root = dataset_path.resolve(strict=True)
    if output_dir.resolve().is_relative_to(root) or output_dir.exists():
        raise ContractError('Output must be new and outside the source dataset.')
    frozen = checked_json(source_manifest, source_manifest_sha256)
    if frozen.get('schema_version') != 'diagvul.training-source.v1' or frozen.get('status') != 'completed':
        raise ContractError('A completed training source lock is required; freeze the dataset first.')
    validate_files(root, frozen.get('files'))
    actual_files = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
    if actual_files != set(frozen['files']):
        raise ContractError('Source file inventory differs from its lock.')
    data = load_from_disk(str(root))
    if not isinstance(data, DatasetDict) or split not in data:
        raise ContractError('DatasetDict has no requested split.')
    expected = frozen.get('splits', {}).get(split)
    if expected != {'rows': len(data[split]), 'fingerprint': data[split]._fingerprint} or len(data[split]) < 1:
        raise ContractError('Source split fingerprint or row count differs from its lock.')
    system = _prompt(system_prompt, system_prompt_sha256)
    user = _prompt(user_prompt, user_prompt_sha256)
    if recipe == 'binary':
        import yaml
        if inference_prompt is None or inference_prompt_sha256 is None:
            raise ContractError('Binary requires an explicit frozen inference prompt.')
        raw = inference_prompt.read_bytes()
        if hashlib.sha256(raw).hexdigest() != inference_prompt_sha256:
            raise ContractError('Inference prompt SHA-256 mismatch.')
        inference = yaml.safe_load(raw)
        wanted = [{'role': 'system', 'content': system}, {'role': 'user', 'content': user.replace('{code}', '{{code}}')}]
        if user.count('{code}') != 1 or '{{code}}' in user or inference != wanted:
            raise ContractError('Binary training and inference prompts are not semantically identical.')
    elif inference_prompt is not None or inference_prompt_sha256 is not None:
        raise ContractError('Inference prompt identity is only supported by the Binary recipe.')
    output_dir.mkdir(parents=True, exist_ok=False)
    seen: set[str] = set()
    counts: Counter[str] = Counter()
    try:
        for name, raw in [('source.lock.json', source_manifest.read_bytes()), ('system.txt', system_prompt.read_bytes()), ('user.txt', user_prompt.read_bytes())]:
            with (output_dir / name).open('xb') as stream:
                stream.write(raw)
        if recipe == 'binary':
            with (output_dir / 'inference.prompt.yaml').open('xb') as stream:
                stream.write(inference_prompt.read_bytes())
        with (output_dir / 'samples.jsonl').open('xb') as samples, (output_dir / 'lineage.jsonl').open('xb') as lineage:
            for index, row in enumerate(data[split]):
                record, source = build_record(row, recipe=recipe, system=system, user=user, split=split, source_index=index)
                key = str(source['id'])
                if key in seen:
                    raise ContractError('Duplicate source row identity.')
                seen.add(key)
                counts[source['label']] += 1
                samples.write(canonical(record) + b'\n')
                lineage.write(canonical(source) + b'\n')
        name = 'diagvul_train' if split == 'train' else 'diagvul_valid'
        write_json(output_dir / 'dataset_info.json', {name: {'file_name': 'samples.jsonl', 'formatting': 'sharegpt',
                   'columns': {'messages': 'messages'}, 'tags': {'role_tag': 'role', 'content_tag': 'content',
                   'user_tag': 'user', 'assistant_tag': 'assistant', 'system_tag': 'system'}}})
        validate_files(root, frozen['files'])
        files = {p.name: sha256(p) for p in sorted(output_dir.iterdir()) if p.is_file()}
        if files['source.lock.json'] != source_manifest_sha256 or files['system.txt'] != system_prompt_sha256 or files['user.txt'] != user_prompt_sha256:
            raise ContractError('Input changed while preparing the recipe.')
        if recipe == 'binary' and files['inference.prompt.yaml'] != inference_prompt_sha256:
            raise ContractError('Inference prompt changed while preparing the recipe.')
        manifest = {'schema_version': 'diagvul.training-recipe.v2', 'status': 'completed', 'recipe': recipe,
                    'split': split, 'rows': len(seen), 'labels': dict(counts),
                    'dataset_fingerprint': data[split]._fingerprint, 'source_manifest_sha256': source_manifest_sha256,
                    'converter_sha256': sha256(Path(__file__)), 'files': files}
        write_json(output_dir / 'manifest.json', manifest)
        return manifest
    except Exception as exc:
        write_json(output_dir / 'failure.json', {'status': 'failed', 'error_type': type(exc).__name__})
        raise


def validate_recipe_manifest(path: Path, *, require_train: bool = True) -> dict[str, Any]:
    manifest = json.loads(path.read_bytes())
    allowed = {'train'} if require_train else {'train', 'valid', 'validation'}
    if manifest.get('schema_version') != 'diagvul.training-recipe.v2' or manifest.get('status') != 'completed' or manifest.get('split') not in allowed or manifest.get('recipe') not in RECIPES:
        raise ContractError('A completed recipe with the permitted split is required.')
    required = {'samples.jsonl', 'lineage.jsonl', 'dataset_info.json', 'source.lock.json', 'system.txt', 'user.txt'}
    if manifest['recipe'] == 'binary':
        required.add('inference.prompt.yaml')
    if set(manifest.get('files', {})) != required or (path.parent / 'failure.json').exists():
        raise ContractError('Recipe artifact inventory is incomplete or contains a failed attempt.')
    validate_files(path.parent, manifest['files'])
    if manifest['source_manifest_sha256'] != manifest['files']['source.lock.json']:
        raise ContractError('Source manifest binding mismatch.')
    with (path.parent / 'samples.jsonl').open() as records, (path.parent / 'lineage.jsonl').open() as lineage:
        from itertools import zip_longest
        seen: set[str] = set()
        labels: Counter[str] = Counter()
        for index, (raw, source_raw) in enumerate(zip_longest(records, lineage)):
            if raw is None or source_raw is None:
                raise ContractError('Recipe records and lineage row counts differ.')
            record, source = json.loads(raw), json.loads(source_raw)
            if source.get('output_index' if manifest.get('selection') is not None else 'source_index') != index or source.get('split') != manifest['split'] or source.get('record_sha256') != hashlib.sha256(canonical(record)).hexdigest():
                raise ContractError('Recipe lineage order, split or record identity differs.')
            key = str(source.get('id'))
            if key in seen:
                raise ContractError('Duplicate recipe row identity.')
            seen.add(key)
            if source.get('label') not in {'VUL', 'NOVUL'}:
                raise ContractError('Invalid recipe lineage label.')
            labels[source['label']] += 1
    if dict(labels) != manifest.get('labels'):
        raise ContractError('Recipe label counts differ from its lineage.')
    if type(manifest.get('rows')) is not int or manifest['rows'] < 1 or len(seen) != manifest['rows']:
        raise ContractError('Recipe expected row count differs.')
    if manifest.get('selection') is not None:
        from .stage2 import validate_selection
        validate_selection(path, manifest)
    return manifest


def verify_pairing(first: Path, second: Path) -> dict[str, Any]:
    """Check identical source rows and order across supervision recipes."""
    a, b = validate_recipe_manifest(first), validate_recipe_manifest(second)
    if (a['source_manifest_sha256'], a['dataset_fingerprint'], a['rows']) != (b['source_manifest_sha256'], b['dataset_fingerprint'], b['rows']):
        raise ContractError('Paired recipes do not bind the same frozen source split.')
    fields = ('source_index', 'id', 'source_id', 'source_split', 'split', 'project', 'label', 'code_sha256')
    with (first.parent / 'lineage.jsonl').open() as left, (second.parent / 'lineage.jsonl').open() as right:
        for x, y in zip(left, right, strict=True):
            lx, ly = json.loads(x), json.loads(y)
            if {k: lx[k] for k in fields} != {k: ly[k] for k in fields}:
                raise ContractError('Paired recipe row identity or order differs.')
    return {'status': 'passed', 'rows': a['rows'], 'first_sha256': sha256(first), 'second_sha256': sha256(second)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    public = commands.add_parser('import-public', help='Verify and import a checksummed six-column DiagVul publication.')
    public.add_argument('--package', type=Path, required=True)
    public.add_argument('--checksums-sha256', required=True, help='SHA-256 of the exact SHA256SUMS file.')
    public.add_argument('--output-root', type=Path, required=True)
    public.add_argument('--missing-project', choices=['error', 'empty-string'], default='error',
                        help='Null projects fail unless their explicit internal empty-string representation is selected.')
    freeze = commands.add_parser('freeze-source')
    freeze.add_argument('--dataset', type=Path, required=True)
    freeze.add_argument('--output', type=Path, required=True)
    prepare = commands.add_parser('prepare')
    prepare.add_argument('--dataset-path', type=Path, required=True)
    prepare.add_argument('--source-manifest', type=Path, required=True)
    prepare.add_argument('--source-manifest-sha256', required=True)
    prepare.add_argument('--split', choices=['train', 'valid', 'validation'], required=True)
    prepare.add_argument('--recipe', choices=sorted(RECIPES), required=True)
    for name in ('system-prompt', 'user-prompt'):
        prepare.add_argument('--' + name, type=Path, required=True)
        prepare.add_argument('--' + name + '-sha256', required=True)
    prepare.add_argument('--inference-prompt', type=Path)
    prepare.add_argument('--inference-prompt-sha256')
    prepare.add_argument('--output-dir', type=Path, required=True)
    args = vars(parser.parse_args(argv))
    action = args.pop('action')
    if action == 'import-public':
        from .public_import import import_public
        result = import_public(**args)
    elif action == 'freeze-source':
        result = freeze_source(args['dataset'], args['output'])
    else:
        result = prepare_recipe(**args)
    print(json.dumps(result if action == 'import-public' else
                     {'status': result['status'], 'schema_version': result['schema_version']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
