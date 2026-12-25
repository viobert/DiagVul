from pathlib import Path
from types import SimpleNamespace
import asyncio
import json

import pytest
from datasets import Dataset, DatasetDict, load_from_disk

from diagvul.inference.config import RunConfig, sha256_file
from diagvul.inference.data import Sample, load_dataset
from diagvul.inference.metrics import _binary_metrics, structured_evaluation_setup
from diagvul.inference.runner import _run_sample


def fixture_config(tmp_path, *, task='binary_semantic', extras=None):
    values = {'id': [1, 2], 'source_id': ['a', 'b'], 'code': ['int a;', 'int b;'], 'label': [False, True]}
    values.update(extras or {})
    ds = Dataset.from_dict(values)
    DatasetDict(test=ds).save_to_disk(str(tmp_path / 'data'))
    ds = load_from_disk(str(tmp_path / 'data'))['test']
    return RunConfig(tmp_path / 'config.yaml', tmp_path, {
        'task': task, 'run_id': 'test', 'protocol': {'stop_on_invalid_prediction': True},
        'dataset': {'path': 'data', 'split': 'test', 'rows': 2, 'fingerprint': ds._fingerprint,
                    'positive_count': 1, 'negative_count': 1},
    })



def scoring_config(tmp_path):
    graph = tmp_path / 'cwe.json'
    graph.write_text(json.dumps({'nodes': ['CWE-787', 'CWE-119'],
                                 'parent_to_child': [['CWE-119', 'CWE-787']]}))
    cohort = tmp_path / 'cohort.json'
    cohort.write_text(json.dumps({'cohorts': {'main': {'count': 1, 'ordered_dataset_indices': [14]}}}))
    return RunConfig(tmp_path / 'config.yaml', tmp_path, {
        'task': 'structured_vulnerability', 'run_id': 'synthetic-scoring-test',
        'provider': {'name': 'synthetic', 'model': 'synthetic-model'},
        'evaluation': {'profile': 'fresh_cve_structured_main_v2',
                       'cwe_graph_path': 'cwe.json', 'cwe_graph_sha256': sha256_file(graph)},
        'cohort_manifest': {'path': 'cohort.json', 'sha256': sha256_file(cohort)},
    })


def test_minimal_binary_dataset_needs_no_annotation(tmp_path):
    ds = load_dataset(fixture_config(tmp_path))
    assert ds.column_names == ['id', 'source_id', 'code', 'label']


def test_structured_requires_annotation(tmp_path):
    with pytest.raises(ValueError, match='info_vul'):
        load_dataset(fixture_config(tmp_path, task='structured_vulnerability'))


def test_conflicting_split_is_rejected(tmp_path):
    with pytest.raises(ValueError, match='row split conflicts'):
        load_dataset(fixture_config(tmp_path, extras={'split': ['train', 'test']}))


def test_label_count_drift_is_rejected(tmp_path):
    config = fixture_config(tmp_path)
    config.dataset['positive_count'] = 2
    with pytest.raises(ValueError, match='positive_count'):
        load_dataset(config)


def test_wrong_scoring_profile_fails_before_inference(tmp_path):
    config = scoring_config(tmp_path)
    graph, populations, formula = structured_evaluation_setup(config)
    assert set(populations) == {'main'} and populations['main'] == {14}
    assert formula == '(2 * line_f1 + hierarchical_cwe) / 3'
    config.raw['evaluation']['profile'] = 'structured_vulnerability_primary_v1'
    with pytest.raises(ValueError, match="requires cohort 'p2c2'"):
        structured_evaluation_setup(config)


def test_invalid_prediction_is_persisted_before_stop(tmp_path, monkeypatch):
    config = fixture_config(tmp_path)
    saved = []

    async def infer(*args):
        return {'outcome_status': 'invalid_prediction', 'rendered_prompt': {},
                'protocol_attempts': [], 'prediction_record': {'status': 'invalid_prediction'}}

    async def write(record):
        saved.append(record)

    monkeypatch.setattr('diagvul.inference.runner._infer_binary', infer)
    store = SimpleNamespace(contract_sha256='test', previous_sample=lambda *args: None, write_sample=write)
    sample = Sample(0, 0, {'id': 1, 'source_id': 'a', 'code': 'int a;', 'label': False})
    with pytest.raises(RuntimeError, match='invalid prediction persisted'):
        asyncio.run(_run_sample(transport=None, config=config, store=store, sample=sample,
                                initial_template=[], correction_template=None))
    assert len(saved) == 1 and saved[0]['status'] == 'invalid_prediction'


def test_missing_probabilities_keep_hard_metrics_without_zero_fill():
    rows = [{'prediction': p, 'dataset_label': y, 'probability_vulnerable': None}
            for p, y in [('NOVUL', False), ('NOVUL', False), ('NOVUL', True), ('VUL', True)]]
    config = SimpleNamespace(raw={"run_id": "example"}, task="binary_semantic",
                             provider={"model": "fixture"})
    samples = [{"prediction_record": dict(row, status="ok")} for row in rows]
    result = _binary_metrics(config, samples, smoke=False)
    assert result["metrics"]["confusion"] == dict(tn=2, fp=0, fn=1, tp=1)
    assert result["metrics"]["f1"] == pytest.approx(2/3)
    assert not result["probability_complete"]
    assert "auroc" not in result["metrics"]


def test_svs_v2_gives_no_points_for_vul_label_without_localization(tmp_path):
    from diagvul.inference.metrics import _structured_metrics
    config = scoring_config(tmp_path)
    sample = {
        'id': 14, 'source_id': 'synthetic-test', 'dataset_index': 14, 'selection_position': 0,
        'input': {'ground_truth_issues': [{'line_localization': [{'role': 'root_cause', 'line': 10}],
                                         'cwe_id': ['CWE-787']}]},
        'prediction_record': {'first_pass_valid': True, 'final_valid': True,
                              'correction_attempted': False, 'correction_succeeded': False,
                              'prediction': {'vulnerability': 'VUL', 'issues': [{'lines': [1],
                                             'cwe': ['CWE-999991', 'CWE-999992', 'CWE-999993']}]}}
    }
    metrics = _structured_metrics(config, [sample], smoke=True, run_dir=tmp_path)
    primary = metrics['populations']['main']['primary']
    assert primary['valid_vul_rate'] == 1
    assert primary['line_f1'] == primary['hierarchical_cwe'] == primary['svs_vul'] == 0
