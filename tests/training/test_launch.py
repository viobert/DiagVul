import copy
import json
from pathlib import Path
import sys
import pytest
import yaml
from diagvul.training import launch as l
from diagvul.training.backend import sha256
from diagvul.training.checkpoint import create_checkpoint_manifest
from diagvul.modeling.infer.model_manifest import create_manifest


def compatible_backend():
    bundle = Path(l.__file__).parents[1] / 'resources/patches'
    hook = json.loads((bundle / 'qwen-output-processor-provenance.json').read_bytes())['upstream']
    packed = json.loads((bundle / 'prepartitioned-packed-text-provenance.json').read_bytes())['patches']
    components = {name: {'files': {}} for name in ('megatron_bridge', 'megatron_core')}
    components['megatron_bridge']['files'][hook['path']] = {'sha256': hook['after_sha256']}
    for kind, name in (('bridge', 'megatron_bridge'), ('core', 'megatron_core')):
        for path, record in packed[kind]['files'].items():
            components[name]['files'][path] = {'sha256': record['after_sha256']}
    # The source inventory verifier is separately tested; this fixture retains its
    # capability records while avoiding any external framework installation.
    for record in components.values():
        record['root'] = '/synthetic/immutable/backend'
    return {'components': components}


def scenario(tmp_path, monkeypatch):
    model=tmp_path/'model'; model.mkdir()
    (model/'config.json').write_text('{}')
    (model/'tokenizer.json').write_text('{}')
    (model/'model.safetensors').write_bytes(b'locked-fixture-weights')
    request={'schema_version':l.SCHEMA,'experiment':'rich','run_dir':str(tmp_path/'run'),
             'python_executable':str(Path(sys.executable).resolve()), 'model_root':str(model),
             'devices':list(range(8)), 'master_port':29501}
    backend=tmp_path/'backend.json'; backend.write_text('{}')
    request.update(backend_manifest=str(backend),backend_manifest_sha256=sha256(backend))
    monkeypatch.setattr(l,'verify_backend',lambda path:compatible_backend())
    model_manifest=tmp_path/'model.json'; model_manifest.write_text(json.dumps(create_manifest(model,model_id='fixture',revision='frozen',source='synthetic')))
    request.update(model_manifest=str(model_manifest),model_manifest_sha256=sha256(model_manifest))
    data=tmp_path/'data'; data.mkdir(); dm=data/'manifest.json'; dm.write_text('{}')
    request.update(dataset_manifest=str(dm),dataset_manifest_sha256=sha256(dm))
    monkeypatch.setattr(l,'validate_recipe_manifest',lambda path:{'recipe':'rich'})
    packed=tmp_path/'packed'; packed.mkdir(); pm=packed/'manifest.json'; pm.write_text('{}')
    (packed/'audit.json').write_text('{"pack_rows": 2}')
    request.update(packed_manifest=str(pm),packed_manifest_sha256=sha256(pm))
    packing={'pack_size':114064,'padding_multiple':8,'seed':42,'template':'qwen3_5_nothink','packing_algorithm':'first_fit_shuffle'}
    monkeypatch.setattr(l,'validate_packed_manifest',lambda path:{'recipe':'rich','packing':packing,**{k:request[k] for k in ('dataset_manifest_sha256','model_manifest_sha256','backend_manifest_sha256')}})
    base=tmp_path/'converted'; base.mkdir(); (base/'.metadata').write_bytes(b'fixture'); (base/'model.distcp').write_bytes(b'fixture')
    converted=tmp_path/'converted.json'; converted.write_text(json.dumps(create_checkpoint_manifest(base,'converted_base',{'model_manifest_sha256':sha256(model_manifest),'backend_manifest_sha256':sha256(backend)},step=0)))
    request.update(converted_base_manifest=str(converted),converted_base_manifest_sha256=sha256(converted))
    extra={'model.attention_backend':'flash','model.gradient_accumulation_fusion':False,
        'model.prepartitioned_packed_text':True,
        'model.mtp_num_layers':None,'model.mtp_loss_scaling_factor':0.0,
        'peft.target_modules':l.TARGETS,'peft.dropout':0.05,'dataset.packed_sequence_specs.num_tokenizer_workers':1,
        'dataset.packed_sequence_specs.packed_train_data_path':str(packed/'training.parquet'),
        'dataset.packed_sequence_specs.packed_metadata_path':str(packed/'metadata.json')}
    ep=tmp_path/'extra.json'; ep.write_text(json.dumps(extra)); request.update(extra_config=str(ep),extra_config_sha256=sha256(ep))
    config={**l.CONFIG_FIXED,'preprocessing_num_workers':1,'logging_steps':1,'save_steps':1,'max_steps':3,'num_train_epochs':3.0,
        'learning_rate':1e-4,'lr_scheduler_type':'cosine','warmup_steps':0,'adam_beta1':0.9,'adam_beta2':0.999,
        'adam_epsilon':1e-8,'weight_decay':0.01,'max_grad_norm':1.0,
        'model_name_or_path':str(model),'dataset_dir':str(data),'dataset':'diagvul_train',
        'output_dir':str(tmp_path/'run'/'checkpoints'),'megatron_pretrained_checkpoint':str(base),'extra_config':str(ep)}
    cp=tmp_path/'train.yaml'; cp.write_text(yaml.safe_dump(config)); request.update(training_config=str(cp),training_config_sha256=sha256(cp))
    return request,config,extra


def test_complete_plan_keeps_formal_source_and_schedule(tmp_path, monkeypatch):
    request,config,_=scenario(tmp_path,monkeypatch)
    plan=l.build_plan(request)
    assert plan['training_config']==config
    assert plan['stage_transition'] is None
    assert plan['producer_files']['launch.py']==sha256(Path(l.__file__))
    assert not Path(request['run_dir']).exists()


@pytest.mark.parametrize('field,value', [('do_eval',True),('train_on_prompt',True),('cutoff_len',32768),
    ('report_to','wandb'),('sequence_parallel',True),('max_steps',4),('save_steps',2),('trust_remote_code',True)])
def test_changed_formal_semantics_rejected(tmp_path,monkeypatch,field,value):
    request,config,_=scenario(tmp_path,monkeypatch)
    config[field]=value; path=Path(request['training_config']); path.write_text(yaml.safe_dump(config)); request['training_config_sha256']=sha256(path)
    with pytest.raises(ValueError): l.build_plan(request)


def test_extra_checkpoint_or_online_tracking_cannot_bypass_request(tmp_path,monkeypatch):
    request,_,extra=scenario(tmp_path,monkeypatch)
    extra['checkpoint.load']='/unexpected/old/run'
    path=Path(request['extra_config']); path.write_text(json.dumps(extra)); request['extra_config_sha256']=sha256(path)
    with pytest.raises(ValueError,match='Extra configuration'): l.build_plan(request)


@pytest.mark.parametrize('field,value', [
    ('model.gradient_accumulation_fusion', True),
    ('model.gradient_accumulation_fusion', 0),
    ('model.gradient_accumulation_fusion', None),
    ('model.prepartitioned_packed_text', False),
    ('model.prepartitioned_packed_text', 1),
    ('model.prepartitioned_packed_text', None),
])
def test_training_fusion_and_input_layout_policies_are_explicit(tmp_path, monkeypatch, field, value):
    request, _, extra = scenario(tmp_path, monkeypatch)
    if value is None:
        del extra[field]
    else:
        extra[field] = value
    path = Path(request['extra_config']); path.write_text(json.dumps(extra))
    request['extra_config_sha256'] = sha256(path)
    with pytest.raises(ValueError, match='Extra configuration'):
        l.build_plan(request)


@pytest.mark.parametrize('component,missing', [('megatron_bridge', True), ('megatron_core', False)])
def test_incompatible_backend_fails_before_reading_model_weights(tmp_path, monkeypatch, component, missing):
    request, _, _ = scenario(tmp_path, monkeypatch)
    backend = compatible_backend()
    files = backend['components'][component]['files']
    path = next(iter(files))
    if missing:
        del files[path]
    else:
        files[path]['sha256'] = '0' * 64
    monkeypatch.setattr(l, 'verify_backend', lambda path: backend)
    def unexpected_model_scan(*args, **kwargs):
        raise AssertionError('Capability gate must run before reading model weights')
    monkeypatch.setattr(l, 'validate_model_manifest', unexpected_model_scan)
    with pytest.raises(ValueError, match='reviewed packed-text capability'):
        l.build_plan(request)
    assert not Path(request['run_dir']).exists()


def test_existing_run_and_duplicate_devices_refused(tmp_path,monkeypatch):
    request,_,_=scenario(tmp_path,monkeypatch)
    Path(request['run_dir']).mkdir()
    with pytest.raises(FileExistsError): l.build_plan(request)
    request['devices']=[0]*8
    with pytest.raises(ValueError,match='distinct'): l.build_plan(request,allow_existing_run=True)


def test_allocated_gpu_occupancy_does_not_touch_processes(monkeypatch):
    results=iter(['0, GPU-A\n1, GPU-B\n','GPU-B\n'])
    monkeypatch.setattr(l.subprocess,'check_output',lambda *args,**kwargs:next(results))
    with pytest.raises(ValueError,match='occupied'): l._check_devices([1])


def test_parent_environment_cannot_enable_warmstart_on_resume(tmp_path,monkeypatch):
    request,_,_=scenario(tmp_path,monkeypatch)
    plan=l.build_plan(request); plan['stage_transition']={'step':2}
    monkeypatch.setenv('MEGATRON_BRIDGE_PEFT_WEIGHTS_ONLY_WARM_START','1')
    monkeypatch.setenv('WANDB_API_KEY','synthetic-secret')
    assert l._environment(plan,resume=False)['MEGATRON_BRIDGE_PEFT_WEIGHTS_ONLY_WARM_START']=='1'
    resumed=l._environment(plan,resume=True)
    assert 'MEGATRON_BRIDGE_PEFT_WEIGHTS_ONLY_WARM_START' not in resumed
    assert 'WANDB_API_KEY' not in resumed and resumed['WANDB_MODE']=='disabled'


def log_text(step=3, total=3, loss='1.0', initial=0):
    return (f'Starting training loop at iteration {initial}\n'
            f'iteration {step}/{total} | lm loss: {loss} | grad norm: 0.5 | '
            'number of skipped iterations: 0 | number of nan iterations: 0 |\n')


def test_stage_reset_must_be_observed_in_log_and_cannot_happen_on_resume(tmp_path):
    path=tmp_path/'train.log'; path.write_text(log_text())
    with pytest.raises(ValueError,match='evidence'):
        l.audit_training_log(path,initial_step=0,total_steps=3,stage_transition={'step':20})
    marker='Loaded PEFT adapter weights from checkpoint step 20; reset TrainState, optimizer, scheduler, and RNG for a new fine-tuning stage.\n'
    path.write_text(marker+log_text())
    assert l.audit_training_log(path,initial_step=0,total_steps=3,stage_transition={'step':20})['stage_reset_verified']
    with pytest.raises(ValueError,match='Unexpected'):
        l.audit_training_log(path,initial_step=0,total_steps=3,stage_transition=None)
    path.write_text(log_text()+log_text(step=2,loss='nan'))
    with pytest.raises(ValueError,match='nonfinite'):
        l.audit_training_log(path,initial_step=0,total_steps=3,stage_transition=None)


def test_worker_failure_is_recorded_and_run_lock_is_released(tmp_path,monkeypatch):
    import fcntl
    request,_,_=scenario(tmp_path,monkeypatch)
    rp=tmp_path/'request.json'; rp.write_text(json.dumps(request))
    monkeypatch.setattr(l,'_check_devices',lambda devices:None)
    class FailedWorker:
        pid=999999
        def wait(self): return 2
    monkeypatch.setattr(l.subprocess,'Popen',lambda *args,**kwargs:FailedWorker())
    with pytest.raises(RuntimeError,match='status 2'): l.run_request(rp)
    run=Path(request['run_dir'])
    failure=json.loads((run/'attempts/initial_0001/failed.json').read_bytes())
    assert failure['status']=='failed'
    assert not list(run.rglob('completed.json'))
    with (run/'.active.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)


def test_completed_marker_requires_checkpoint_audit(tmp_path,monkeypatch):
    request,_,_=scenario(tmp_path,monkeypatch)
    rp=tmp_path/'request.json'; rp.write_text(json.dumps(request))
    monkeypatch.setattr(l,'_check_devices',lambda devices:None)
    class Worker:
        pid=999999
        def wait(self): return 0
    def start(*args,**kwargs):
        kwargs['stdout'].write(log_text()); kwargs['stdout'].flush()
        return Worker()
    monkeypatch.setattr(l.subprocess,'Popen',start)
    with pytest.raises(FileNotFoundError): l.run_request(rp)
    attempt=Path(request['run_dir'])/'attempts/initial_0001'
    assert (attempt/'log_audit.json').is_file() and (attempt/'failed.json').is_file()
    assert not (attempt/'completed.json').exists()


def resume_scenario(tmp_path, monkeypatch):
    request,_,_=scenario(tmp_path,monkeypatch)
    rp=tmp_path/'request.json'; rp.write_text(json.dumps(request))
    plan=l.build_plan(request)
    run=Path(request['run_dir']); run.mkdir()
    contract=run/'contract.json'; contract.write_text(json.dumps(plan))
    checkpoint_root=run/'checkpoints/iter_0000001'; checkpoint_root.mkdir(parents=True)
    cp=tmp_path/'resume.json'; cp.write_text('{}')
    checkpoint={'kind':'megatron_lora','step':1,'root':str(checkpoint_root),
                'bindings':{'run_contract_sha256':sha256(contract),**{k:request[k] for k in ('model_manifest_sha256','backend_manifest_sha256')}}}
    original=l.validate_checkpoint_manifest
    monkeypatch.setattr(l,'validate_checkpoint_manifest',lambda path: checkpoint if path==cp else original(path))
    monkeypatch.setattr(l,'_check_devices',lambda devices:None)
    kwargs={'resume_checkpoint':cp,'resume_checkpoint_sha256':sha256(cp),'run_contract_sha256':sha256(contract)}
    return request,rp,run,kwargs


def test_resume_refuses_drift_or_later_checkpoint_without_launch(tmp_path,monkeypatch):
    request,rp,run,kwargs=resume_scenario(tmp_path,monkeypatch)
    (run/'checkpoints/iter_0000002').mkdir()
    with pytest.raises(ValueError,match='Later checkpoint'): l.run_request(rp,**kwargs)
    assert not (run/'attempts').exists()
    request['master_port']=29502; rp.write_text(json.dumps(request))
    with pytest.raises(ValueError,match='Resume changes'): l.run_request(rp,**kwargs)


def test_failed_resume_retries_same_checkpoint_in_a_new_immutable_attempt(tmp_path,monkeypatch):
    _,rp,run,kwargs=resume_scenario(tmp_path,monkeypatch)
    class FailedWorker:
        pid=999999
        def wait(self): return 2
    monkeypatch.setattr(l.subprocess,'Popen',lambda *args,**kwargs:FailedWorker())
    for _ in range(2):
        with pytest.raises(RuntimeError): l.run_request(rp,**kwargs)
    for number in (1,2):
        attempt=run/f'attempts/resume_0000001_{number:04d}'
        assert (attempt/'failed.json').is_file()
        extra=json.loads((attempt/'extra.json').read_bytes())
        assert extra['checkpoint.ckpt_step']==1
        assert extra['checkpoint.load_optim'] is extra['checkpoint.load_rng'] is True
        assert extra['checkpoint.finetune'] is False


def test_paper_two_epoch_schedule_is_explicit_and_distinct_from_history(tmp_path,monkeypatch):
    request,config,_=scenario(tmp_path,monkeypatch)
    historical=l.build_plan(request)
    config.update(num_train_epochs=2.0,max_steps=2)
    path=Path(request['training_config']); path.write_text(yaml.safe_dump(config))
    request['training_config_sha256']=sha256(path)
    paper=l.build_plan(request)
    assert paper['training_config']['max_steps']==2
    assert paper['training_config']['num_train_epochs']==2.0
    assert paper['request']['training_config_sha256']!=historical['request']['training_config_sha256']


@pytest.mark.parametrize('experiment,target', [
    ('rich_to_schema_balanced', 'schema'),
    ('binary_to_schema_balanced', 'schema'),
    ('binary_to_binary_balanced', 'binary'),
])
def test_stage_two_registration_excludes_three_epoch_direct_schedule(tmp_path, monkeypatch, experiment, target):
    _, config, extra = scenario(tmp_path, monkeypatch)
    assert l.EXPERIMENTS[experiment] == target
    with pytest.raises(ValueError, match='two epochs'):
        l._validate_config(config, extra, experiment)
    config.update(num_train_epochs=2, max_steps=2, learning_rate=5e-5)
    l._validate_config(config, extra, experiment)
