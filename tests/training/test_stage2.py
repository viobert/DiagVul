import copy
import hashlib
import json
from pathlib import Path

import pytest
from diagvul.training import recipes as r
from diagvul.training import stage2 as s


def population():
    return [{'source_index': i, 'split': 'train', 'id': i, 'source_id': 'official',
             'project': ['a', 'b', 'c'][i % 3], 'label': 'VUL' if i < 3 else 'NOVUL'} for i in range(15)]


def source_recipe(tmp_path, recipe='schema', rows=None):
    root = tmp_path / recipe; root.mkdir()
    rows = population() if rows is None else rows
    with (root / 'samples.jsonl').open('wb') as samples, (root / 'lineage.jsonl').open('wb') as lineage:
        for row in rows:
            target = {'vulnerability': row['label'], 'issues': [{'lines': [1], 'cwe': ['CWE-787']}] if row['label'] == 'VUL' else []}
            record = {'messages': [{'role': 'system', 'content': 'system'}, {'role': 'user', 'content': 'code'},
                                   {'role': 'assistant', 'content': row['label'] if recipe == 'binary' else json.dumps(target)}]}
            samples.write(json.dumps(record).encode() + b'\n')
            lineage.write(r.canonical({**row, 'record_sha256': hashlib.sha256(r.canonical(record)).hexdigest()}) + b'\n')
    for name in ('system.txt', 'user.txt', 'dataset_info.json', 'source.lock.json'):
        (root / name).write_text('{}\n')
    if recipe == 'binary':
        (root / 'inference.prompt.yaml').write_text('[]\n')
    manifest = {'schema_version': 'diagvul.training-recipe.v2', 'status': 'completed', 'recipe': recipe,
                'split': 'train', 'rows': 15, 'labels': {'VUL': 3, 'NOVUL': 12}, 'dataset_fingerprint': 'fixture',
                'source_manifest_sha256': r.sha256(root / 'source.lock.json'),
                'files': {p.name: r.sha256(p) for p in root.iterdir()}}
    r.write_json(root / 'manifest.json', manifest)
    return root / 'manifest.json'


def test_hamilton_exact_counts_and_deterministic_ties():
    assert s.quotas({'c': 1, 'b': 1, 'a': 1}, 2) == {'c': 0, 'b': 1, 'a': 1}
    assert s.quotas({'VUL': 11415, 'NOVUL': 99748}, 22830) == {'VUL': 2344, 'NOVUL': 20486}
    with pytest.raises(r.ContractError): s.quotas({'a': 2}, 3)


def test_two_retained_selections_have_equal_size_and_keep_source_order():
    rows = population()
    balanced, bm = s.select_positions(rows, 'balanced', 42)
    natural, nm = s.select_positions(rows, 'natural', 42)
    assert balanced == sorted(set(balanced)) and natural == sorted(set(natural))
    assert len(balanced) == len(natural) == 6
    assert set(range(3)) <= set(balanced)
    assert bm['target_labels'] == {'VUL': 3, 'NOVUL': 3}
    assert nm['target_labels'] == {'VUL': 1, 'NOVUL': 5}
    assert s.select_positions(rows, 'balanced', 42)[0] == balanced
    rows[0]['split'] = 'test'
    with pytest.raises(r.ContractError): s.select_positions(rows, 'balanced', 42)


@pytest.mark.parametrize('mode', ['balanced', 'natural'])
def test_subset_keeps_message_bytes_and_explicit_release_binding(tmp_path, mode):
    source = source_recipe(tmp_path)
    out = tmp_path / mode
    args = dict(source_manifest=source, source_manifest_sha256=r.sha256(source), mode=mode, seed=42, output_dir=out)
    result = s.prepare_subset(**args)
    assert r.validate_recipe_manifest(out / 'manifest.json') == result
    assert result['source_manifest_sha256'] == json.loads(source.read_bytes())['source_manifest_sha256']
    with pytest.raises(r.ContractError): s.prepare_subset(**args)
    # Updating a forged subset's own hashes must not hide a changed message.
    lines = (out / 'samples.jsonl').read_bytes().splitlines(keepends=True)
    lines[0] = lines[0].replace(b'code', b'changed')
    (out / 'samples.jsonl').write_bytes(b''.join(lines))
    result['files']['samples.jsonl'] = r.sha256(out / 'samples.jsonl')
    (out / 'manifest.json').write_bytes(r.canonical(result))
    with pytest.raises(r.ContractError): r.validate_recipe_manifest(out / 'manifest.json')


def test_subset_sampling_policy_and_source_drift_are_rejected(tmp_path):
    source = source_recipe(tmp_path); out = tmp_path / 'balanced'
    result = s.prepare_subset(source_manifest=source, source_manifest_sha256=r.sha256(source), mode='balanced', seed=42, output_dir=out)
    result['selection']['seed'] = 7
    (out / 'manifest.json').write_bytes(r.canonical(result))
    with pytest.raises(r.ContractError): r.validate_recipe_manifest(out / 'manifest.json')
    source.write_text('{}')
    with pytest.raises(r.ContractError, match='SHA-256'): r.validate_recipe_manifest(out / 'manifest.json')


def backend():
    return {'environment': {}, 'components': {'megatron_bridge': {'module': 'megatron.bridge',
            'includes': ['src'], 'import_root': 'src', 'license_files': [],
            'files': {s.WARM_START_SETUP: {'sha256': s.WARM_START_SHA256}, 'src/other.py': {'sha256': 'f' * 64}}}}}


def test_only_audited_setup_change_is_accepted_between_stages():
    current = backend(); prior = copy.deepcopy(current)
    prior['components']['megatron_bridge']['files'][s.WARM_START_SETUP]['sha256'] = 'b' * 64
    s.validate_backend_transition(prior, current)
    current['components']['megatron_bridge']['files']['src/other.py']['sha256'] = 'c' * 64
    with pytest.raises(r.ContractError, match='Unaudited'): s.validate_backend_transition(prior, current)
    with pytest.raises(r.ContractError, match='audited'): s.validate_backend_transition(prior, prior)


def stage_binding(tmp_path, monkeypatch, experiment='rich_to_schema_balanced'):
    initial, target, _ = s.TRANSITIONS[experiment]
    source = source_recipe(tmp_path, target)
    output = tmp_path / 'subset'
    dataset = s.prepare_subset(source_manifest=source, source_manifest_sha256=r.sha256(source),
                               mode='balanced', seed=42, output_dir=output)
    source_backend = tmp_path / 'source-backend.json'; source_backend.write_text('{}')
    first = source if initial == target else source_recipe(tmp_path, initial)
    packed = tmp_path / 'packed'; packed.mkdir()
    packed_manifest = packed / 'manifest.json'; packed_manifest.write_text('{}')
    (packed / 'audit.json').write_text('{"pack_rows": 10}')
    contract = {'schema_version': 'diagvul.megatron-run.v1', 'experiment': initial,
                'training_config': {'save_steps': 5, 'max_steps': 15, 'num_train_epochs': 3.0, 'gradient_accumulation_steps': 2},
                'request': {'experiment': initial, 'model_manifest_sha256': 'a' * 64,
                            'backend_manifest': str(source_backend), 'backend_manifest_sha256': r.sha256(source_backend),
                            'dataset_manifest': str(first), 'dataset_manifest_sha256': r.sha256(first),
                            'packed_manifest': str(packed_manifest), 'packed_manifest_sha256': r.sha256(packed_manifest)}}
    run = tmp_path / 'run.json'; r.write_json(run, contract)
    ckpt = {'root': str(tmp_path / 'iter_0000010'), 'kind': 'megatron_lora', 'step': 10,
            'bindings': {'model_manifest_sha256': 'a' * 64, 'backend_manifest_sha256': r.sha256(source_backend),
                         'run_contract_sha256': r.sha256(run)}}
    ckpt_path = tmp_path / 'checkpoint.json'; r.write_json(ckpt_path, ckpt)
    request = {'experiment': experiment, 'model_manifest_sha256': 'a' * 64,
               'stage1_run_contract': str(run), 'stage1_run_contract_sha256': r.sha256(run),
               'stage1_checkpoint_manifest': str(ckpt_path), 'stage1_checkpoint_manifest_sha256': r.sha256(ckpt_path)}
    monkeypatch.setattr(s, 'validate_checkpoint_manifest', lambda path: ckpt)
    monkeypatch.setattr(s, 'validate_packed_manifest', lambda path: {'recipe': initial, **{
        key: contract['request'][key] for key in ('dataset_manifest_sha256', 'model_manifest_sha256', 'backend_manifest_sha256')}})
    monkeypatch.setattr(s, 'verify_backend', lambda path: backend())
    calls=[]
    monkeypatch.setattr(s, 'verify_pairing', lambda first, second: calls.append((first, second)))
    return request, dataset, ckpt, calls


@pytest.mark.parametrize('experiment', ['rich_to_schema_balanced', 'binary_to_schema_balanced',
                                        'binary_to_binary_balanced'])
def test_stage_binding_keeps_model_release_and_epoch_two(tmp_path, monkeypatch, experiment):
    request, dataset, ckpt, calls = stage_binding(tmp_path, monkeypatch, experiment)
    result = s.validate_stage2_binding(request, dataset, backend())
    assert result['step'] == 10 and result['reset_train_state']
    assert result['load_optimizer'] is result['load_scheduler'] is result['load_rng'] is False
    assert len(calls) == 1
    assert str(calls[0][1]) == dataset['selection']['source_recipe_manifest']
    ckpt['step'] = 5
    with pytest.raises(r.ContractError, match='epoch-2'): s.validate_stage2_binding(request, dataset, backend())


@pytest.mark.parametrize('case', ['source_run', 'base_model', 'backend', 'selection'])
def test_stage_binding_rejects_wrong_experiment_identity(tmp_path, monkeypatch, case):
    request, dataset, ckpt, _ = stage_binding(tmp_path, monkeypatch)
    if case == 'source_run': ckpt['bindings']['run_contract_sha256'] = 'b' * 64
    if case == 'base_model': request['model_manifest_sha256'] = 'b' * 64
    if case == 'backend': ckpt['bindings']['backend_manifest_sha256'] = 'b' * 64
    if case == 'selection': request['experiment'] = 'rich_to_schema_natural'
    with pytest.raises(r.ContractError): s.validate_stage2_binding(request, dataset, backend())


@pytest.mark.parametrize('packs,epochs,selected,rejected', [
    (5, 2.0, 5, 6), (6, 2.0, 6, 3),
    (5, 3.0, 6, 5), (6, 3.0, 6, 9),
])
def test_stage2_selects_paper_final_without_relabeling_historical_second_save(
        tmp_path, monkeypatch, packs, epochs, selected, rejected):
    import math

    request, dataset, ckpt, _ = stage_binding(tmp_path, monkeypatch)
    run = Path(request['stage1_run_contract'])
    prior = json.loads(run.read_bytes())
    audit = Path(prior['request']['packed_manifest']).parent / 'audit.json'
    audit.write_text(json.dumps({'pack_rows': packs}))
    prior['training_config'].update(num_train_epochs=epochs, save_steps=math.ceil(packs / 2),
                                    max_steps=math.ceil(packs * epochs / 2))
    run.write_bytes(r.canonical(prior))
    request['stage1_run_contract_sha256'] = r.sha256(run)
    ckpt['bindings']['run_contract_sha256'] = r.sha256(run)
    ckpt['step'] = selected
    result = s.validate_stage2_binding(request, dataset, backend())
    assert result['step'] == selected
    assert result['source_checkpoint_selection']['source_pack_rows'] == packs
    assert result['source_checkpoint_selection']['selection'] == (
        'paper_two_epoch_final' if epochs == 2.0 else 'historical_second_save')
    ckpt['step'] = rejected
    with pytest.raises(r.ContractError, match='epoch-2'):
        s.validate_stage2_binding(request, dataset, backend())


def test_stage2_rejects_changed_source_packing_identity(tmp_path, monkeypatch):
    request, dataset, _, _ = stage_binding(tmp_path, monkeypatch)
    prior = json.loads(Path(request['stage1_run_contract']).read_bytes())
    Path(prior['request']['packed_manifest']).write_text('{"changed": true}')
    with pytest.raises(r.ContractError, match='SHA-256'):
        s.validate_stage2_binding(request, dataset, backend())


def published_fixture(monkeypatch):
    rows = population()
    for i, row in enumerate(rows, 1):
        row.update(id=i, source_split='train', source_id=f"publication:sha256:{'a' * 64}/train/{i}")
    rows[0]['project'] = ''
    identity = b''.join(r.canonical([row['id'], row['project'] or None, row['label'] == 'VUL']) + b'\n'
                        for row in rows)
    # Three positives and one negative per project in the prescribed source order.
    ids = b'1\n2\n3\n10\n11\n12\n'
    monkeypatch.setattr(s, 'TRAIN_METADATA_SHA256', hashlib.sha256(identity).hexdigest())
    monkeypatch.setattr(s, 'BALANCED_IDS_SHA256', hashlib.sha256(ids).hexdigest())
    return rows, ids


@pytest.mark.parametrize('recipe', ['binary', 'schema'])
def test_public_selection_uses_checked_ids_for_both_recipes(tmp_path, monkeypatch, recipe):
    rows, ids = published_fixture(monkeypatch)
    file = tmp_path / 'ids.txt'
    file.write_bytes(ids)
    source = source_recipe(tmp_path, recipe, rows)
    out = tmp_path / 'subset'
    result = s.prepare_subset(source_manifest=source, source_manifest_sha256=r.sha256(source),
                              mode='balanced', seed=42, output_dir=out, balanced_train_ids=file)
    assert result['selection']['balanced_ids_sha256'] == s.BALANCED_IDS_SHA256
    file.write_bytes(b'changed')
    assert r.validate_recipe_manifest(out / 'manifest.json') == result
    assert [json.loads(line)['id'] for line in (out / 'lineage.jsonl').read_text().splitlines()] == [1, 2, 3, 10, 11, 12]
    if recipe == 'binary':
        prompt = out / 'inference.prompt.yaml'
        assert prompt.read_bytes() == (source.parent / prompt.name).read_bytes()
        prompt.write_bytes(b'other')
        result['files'][prompt.name] = r.sha256(prompt)
        (out / 'manifest.json').write_bytes(r.canonical(result))
        with pytest.raises(r.ContractError, match='source prompt'):
            r.validate_recipe_manifest(out / 'manifest.json')


@pytest.mark.parametrize('case', ['absent', 'changed', 'package', 'label', 'project', 'id', 'seed', 'mode'])
def test_public_selection_rejects_identity_changes(monkeypatch, case):
    rows, ids = published_fixture(monkeypatch)
    if case == 'absent':
        ids = None
    elif case == 'changed':
        ids = ids.replace(b'10', b'13')
    elif case == 'package':
        rows[5]['source_id'] = f"publication:sha256:{'b' * 64}/train/6"
    elif case in ('label', 'project', 'id'):
        rows[1][case] = rows[5][case]
    with pytest.raises(r.ContractError):
        s.select_positions(rows, 'natural' if case == 'mode' else 'balanced',
                           43 if case == 'seed' else 42, balanced_ids=ids)


def test_binary_control_cannot_substitute_a_different_parent_or_target(tmp_path, monkeypatch):
    request, dataset, _, _ = stage_binding(tmp_path, monkeypatch, 'binary_to_schema_balanced')
    for experiment in ('rich_to_schema_balanced', 'binary_to_binary_balanced'):
        with pytest.raises(r.ContractError):
            s.validate_stage2_binding({**request, 'experiment': experiment}, dataset, backend())


def test_binary_continuation_requires_same_full_source(tmp_path, monkeypatch):
    request, dataset, _, _ = stage_binding(tmp_path, monkeypatch, 'binary_to_binary_balanced')
    source = tmp_path / 'other.json'
    source.write_text('{}')
    dataset['selection'].update(source_recipe_manifest=str(source), source_recipe_manifest_sha256=r.sha256(source))
    with pytest.raises(r.ContractError, match='original binary'):
        s.validate_stage2_binding(request, dataset, backend())
