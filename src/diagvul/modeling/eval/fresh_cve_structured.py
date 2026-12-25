"""Fresh-CVE main-cohort adapter using the DiagVul validators and SVS-v2."""
import argparse
import dataclasses
import hashlib
import json
import tomllib
from pathlib import Path
from types import SimpleNamespace
from datasets import load_from_disk
from diagvul.modeling.infer.cohorts import load_cohort_manifest
from diagvul.modeling.infer.source_provenance import validate_source_provenance
from diagvul.modeling.eval.structured_contracts import load_structured_evaluation_contract
from diagvul.modeling.eval.structured_vulnerability import _environment_bindings, ground_truth_issue, load_and_validate_metadata, load_cwe_graph, load_prediction_rows, validate_prediction_row
from diagvul.modeling.eval.metrics.structured_vulnerability import score_structured_sample, aggregate_structured_scores

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def canonical(x):
    return hashlib.sha256(json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--predictions', type=Path, required=True)
    p.add_argument('--contract', type=Path, required=True)
    p.add_argument('--contract-sha256', required=True)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--dataset-contract', type=Path, required=True)
    p.add_argument('--project-root', type=Path, required=True)
    p.add_argument('--cohort', required=True)
    p.add_argument('--kind', choices=['smoke', 'full'], required=True)
    args = p.parse_args()
    contract = load_structured_evaluation_contract(args.contract, args.contract_sha256, project_root=args.project_root.resolve())
    scopepath = args.dataset_contract.resolve()
    scope = json.loads(scopepath.read_text())
    if not (scope['dataset_fingerprint'] == contract.dataset.fingerprint and scope['single_issue_main_count'] == contract.selection.count):
        raise ValueError("Evaluation contract failed: scope['dataset_fingerprint'] == contract.dataset.fingerprint and scope['single_issue_main_count'] == contract.selection.count")
    for rel, h in scope['files'].items():
        if not sha(scopepath.parent / rel) == h:
            raise ValueError('Evaluation contract failed: sha(scopepath.parent / rel) == h')
    ds = load_from_disk(str(args.dataset))
    if not list(ds) == ['test']:
        raise ValueError("Evaluation contract failed: list(ds) == ['test']")
    ds = ds['test']
    if not (len(ds) == contract.dataset.rows and ds._fingerprint == scope['dataset_fingerprint']):
        raise ValueError("Evaluation contract failed: len(ds) == contract.dataset.rows and ds._fingerprint == scope['dataset_fingerprint']")
    if not (contract.dataset.rows == len(ds) and contract.dataset.fingerprint == ds._fingerprint):
        raise ValueError('Evaluation contract failed: contract.dataset.rows == len(ds) and contract.dataset.fingerprint == ds._fingerprint')
    manifest = load_cohort_manifest(contract.selection.manifest.path, contract.selection.manifest.sha256)
    cohort = manifest.select(args.cohort)
    if not cohort.count == (len(scope['smoke_indices']) if args.kind == 'smoke' else contract.selection.count):
        raise ValueError("Evaluation contract failed: cohort.count == (len(scope['smoke_indices']) if args.kind == 'smoke' else contract.selection.count)")
    if not list(cohort.ordered_dataset_indices) == scope['smoke_indices' if args.kind == 'smoke' else 'main_indices']:
        raise ValueError("Evaluation contract failed: list(cohort.ordered_dataset_indices) == scope['smoke_indices' if args.kind == 'smoke' else 'main_indices']")
    pred_sha, rows = load_prediction_rows(args.predictions, cohort.count)
    metapath = Path(str(args.predictions) + '.meta.json')
    raw = json.loads(metapath.read_text())
    if args.kind == 'full':
        metadata = load_and_validate_metadata(metapath, manifest=manifest, main=cohort, contract=contract)
    else:
        if not raw['schema_version'] == contract.result.metadata_schema_version:
            raise ValueError("Evaluation contract failed: raw['schema_version'] == contract.result.metadata_schema_version")
        if not (raw['artifact_mode'] == 'smoke_inference' and raw['run_purpose'] == 'smoke'):
            raise ValueError("Evaluation contract failed: raw['artifact_mode'] == 'smoke_inference' and raw['run_purpose'] == 'smoke'")
        if not not validate_source_provenance(raw['source_provenance'])['dirty']:
            raise ValueError("Evaluation contract failed: not validate_source_provenance(raw['source_provenance'])['dirty']")
        if not (raw['dataset']['fingerprint'] == ds._fingerprint and raw['dataset']['split_rows'] == len(ds)):
            raise ValueError("Evaluation contract failed: raw['dataset']['fingerprint'] == ds._fingerprint and raw['dataset']['split_rows'] == len(ds)")
        if not (raw['selection']['selected_rows'] == cohort.count and raw['selection']['cohort_name'] == cohort.name):
            raise ValueError("Evaluation contract failed: raw['selection']['selected_rows'] == cohort.count and raw['selection']['cohort_name'] == cohort.name")
        if not raw['task_config']['sha256'] == contract.task.file.sha256:
            raise ValueError("Evaluation contract failed: raw['task_config']['sha256'] == contract.task.file.sha256")
        if not raw['generation'] == dict(contract.generation):
            raise ValueError("Evaluation contract failed: raw['generation'] == dict(contract.generation)")
        if not raw['serving']['thinking_enabled'] is False:
            raise ValueError("Evaluation contract failed: raw['serving']['thinking_enabled'] is False")
        model = raw['model']
        metadata = SimpleNamespace(experiment_version=raw['experiment_version'], run_id=raw['run_id'], model_id=model['served_model_name'], model_revision=model['revision'], tokenizer_revision=raw['tokenizer']['revision'], model_manifest_sha256=model['manifest_sha256'], model_manifest_canonical_sha256=model['manifest_canonical_sha256'], effective_chat_protocol_sha256=raw['tokenizer']['effective_chat_protocol']['identity_sha256'], hf_overrides_sha256=canonical(raw['serving']['hf_overrides']), data_parallel_size=raw['serving']['data_parallel_size'], environment_bindings=_environment_bindings(raw))
    graph = load_cwe_graph(contract.scoring.cwe_graph.path, contract.scoring.cwe_graph.sha256)
    scored, audit = ([], [])
    for position, (row, index, id_) in enumerate(zip(rows, cohort.ordered_dataset_indices, cohort.ordered_ids, strict=True)):
        source = ds[index]
        if not source['id'] == id_:
            raise ValueError("Evaluation contract failed: source['id'] == id_")
        obs = validate_prediction_row(row, position=position, dataset_index=index, expected_id=id_, source=source, metadata=metadata, contract=contract)
        gt = ground_truth_issue(source, dataset_index=index, hierarchy=graph.hierarchy)
        score = score_structured_sample(gt, graph.hierarchy, final_valid=obs.final_valid, predicted_vulnerability=obs.vulnerability, predicted_lines=obs.lines, predicted_cwes=obs.cwes)
        scored.append(score)
        audit.append({'id': id_, 'dataset_index': index, 'prediction': row['prediction'], 'ground_truth': dataclasses.asdict(gt), 'score': dataclasses.asdict(score), 'prediction_record_sha256': canonical(row)})
    aggregate = aggregate_structured_scores(scored)
    profile = tomllib.loads(contract.scoring.profile.path.read_text())
    if not profile['schema_version'] == 'diagvul.fresh-cve-structured-main-profile.v1':
        raise ValueError("Evaluation contract failed: profile['schema_version'] == 'diagvul.fresh-cve-structured-main-profile.v1'")
    if not profile['cohorts'] == {'main_name': contract.selection.cohort_name, 'main_count': contract.selection.count}:
        raise ValueError("Evaluation contract failed: profile['cohorts'] == {'main_name': contract.selection.cohort_name, 'main_count': contract.selection.count}")
    if not profile['structured_score']['formula'] == '(2 * line_f1 + hierarchical_cwe) / 3':
        raise ValueError("Evaluation contract failed: profile['structured_score']['formula'] == '(2 * line_f1 + hierarchical_cwe) / 3'")
    payload = {'schema_version': 'diagvul.fresh-cve-structured-metrics.v1', 'kind': args.kind, 'task': 'structured_vulnerability_single_issue', 'run_id': raw['run_id'], 'model': raw['model'], 'dataset_fingerprint': ds._fingerprint, 'cohort': cohort.name, 'sample_count': cohort.count, 'evaluation_identity': contract.identity_sha256, 'main': dataclasses.asdict(aggregate), 'first_pass_valid_count': sum((r['first_pass_valid'] for r in rows)), 'correction_attempted_count': sum((r['correction_attempted'] for r in rows)), 'source_provenance': raw['source_provenance'], 'artifacts': {'predictions': {'path': str(args.predictions.resolve()), 'sha256': pred_sha}, 'metadata': {'path': str(metapath.resolve()), 'sha256': sha(metapath)}, 'eval_contract': {'path': str(args.contract.resolve()), 'sha256': args.contract_sha256}, 'dataset_contract': {'path': str(scopepath.resolve()), 'sha256': sha(scopepath)}, 'scorer': {'path': str(Path(__file__).resolve()), 'sha256': sha(__file__)}}}
    out = args.predictions.parent / 'metrics.fresh-structured.json'
    auditpath = args.predictions.parent / 'scores.fresh-structured.jsonl'
    if not (not out.exists() and (not auditpath.exists())):
        raise ValueError('Evaluation contract failed: not out.exists() and (not auditpath.exists())')
    auditpath.write_text(''.join((json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in audit)))
    payload['artifacts']['sample_scores'] = {'path': str(auditpath.resolve()), 'sha256': sha(auditpath)}
    if not sha(args.predictions) == pred_sha:
        raise ValueError('Evaluation contract failed: sha(args.predictions) == pred_sha')
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'status': 'passed', 'run_id': raw['run_id'], 'samples': cohort.count, 'final_valid': aggregate.final_valid_count, 'svs_vul_v2': aggregate.end_to_end.structured_score, 'metrics': str(out)}, ensure_ascii=False))
if __name__ == '__main__':
    main()
