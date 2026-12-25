import json
from pathlib import Path
import pytest
from diagvul.training import backend as b
from diagvul.training import checkpoint as c


def backend_spec(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "_environment", lambda packages: {"python":"3.11.0","metadata_policy":b.METADATA_POLICY,"packages":{n:"1" for n in packages}})
    components={}
    for name in sorted(b.REQUIRED_COMPONENTS):
        root=tmp_path/name; package=root/"src"/Path(*b.COMPONENT_MODULES[name].split(".")); package.mkdir(parents=True)
        (package/"__init__.py").write_text("VALUE = 1\n")
        (root/"LICENSE").write_text("Synthetic license fixture")
        components[name]={"root":str(root),"includes":["src", "LICENSE"],"module":b.COMPONENT_MODULES[name],"import_root":"src", "license_files":["LICENSE"],"source":{"revision":"fixture"}}
    return {"components":components}


def test_backend_locks_complete_source_and_extra_files(tmp_path, monkeypatch):
    spec=backend_spec(tmp_path,monkeypatch)
    manifest=tmp_path/"backend.json"; manifest.write_text(json.dumps(b.create_backend_manifest(spec)))
    assert b.verify_backend(manifest)["schema_version"]==b.SCHEMA
    root=Path(spec["components"]["llamafactory"]["root"])
    (root/"src"/"llamafactory"/"unlocked.py").write_text("x=1")
    with pytest.raises(ValueError,match="drift"): b.verify_backend(manifest)


def test_backend_refuses_partial_package_and_symlinks(tmp_path, monkeypatch):
    spec=backend_spec(tmp_path,monkeypatch)
    component=spec["components"]["llamafactory"]
    root=Path(component["root"])
    (root/"src"/"llamafactory"/"extra.py").write_text("x=1")
    component["includes"]=["src/llamafactory/__init__.py","LICENSE"]
    with pytest.raises(ValueError,match="entire"): b.create_backend_manifest(spec)
    component["includes"]=["src","LICENSE"]
    (root/"src"/"llamafactory"/"linked.py").symlink_to(root/"LICENSE")
    with pytest.raises(ValueError,match="symlink"): b.create_backend_manifest(spec)


def test_converted_checkpoint_manifest_detects_drift(tmp_path):
    root=tmp_path/"base"; root.mkdir()
    (root/".metadata").write_bytes(b"synthetic-metadata")
    (root/"__0_0.distcp").write_bytes(b"synthetic-tensor")
    manifest=c.create_checkpoint_manifest(root,"converted_base",{"model_manifest_sha256":"a"*64,"backend_manifest_sha256":"b"*64},step=0)
    path=tmp_path/"manifest.json"; path.write_text(json.dumps(manifest))
    assert c.validate_checkpoint_manifest(path)["kind"]=="converted_base"
    (root/"__0_0.distcp").write_bytes(b"changed")
    with pytest.raises(ValueError,match="drift"): c.validate_checkpoint_manifest(path)


def test_untrusted_checkpoint_never_unpickled(tmp_path):
    with pytest.raises(ValueError,match="trust_local_checkpoint"):
        c.audit_megatron_checkpoint(tmp_path,step=1,trust_local_checkpoint=False)


def test_backend_cannot_substitute_unrelated_module(tmp_path, monkeypatch):
    spec=backend_spec(tmp_path,monkeypatch)
    spec['components']['megatron_bridge']['module']='unrelated'
    with pytest.raises(ValueError,match='module identity'): b.create_backend_manifest(spec)


def test_checkpoint_audit_handles_tensor_scalars_and_real_distributed_storage(tmp_path):
    import torch
    from torch.distributed.checkpoint import save
    import yaml
    root=tmp_path/'iter_0000001'; root.mkdir()
    state={'model':{'decoder.adapter.linear_in.weight':torch.ones(2,3)},
           'optimizer':{'exp_avg':torch.ones(2,3)}}
    save(state,checkpoint_id=root)
    rng={'random_rng_state':(1,), 'np_rng_state':(1,), 'torch_rng_state':torch.tensor([1]),
         'cuda_rng_state':torch.tensor([1]),'rng_tracker_states':{}}
    torch.save({'iteration':1,'optimizer':{'param_groups':[{}]},'opt_param_scheduler':{'num_steps':1},
                'rng_state':[rng]},root/'common.pt')
    torch.save({'step':torch.tensor(1),'consumed_train_samples':torch.tensor(2),
                'skipped_train_samples':torch.tensor(0)},root/'train_state.pt')
    (root/'run_config.yaml').write_text(yaml.safe_dump({'checkpoint':{'save_optim':True,'save_rng':True},
                                                      'peft':{'dim':16},'train':{'train_iters':3}}))
    with pytest.warns(UserWarning):
        result=c.create_checkpoint_manifest(root,'megatron_lora',
            {'model_manifest_sha256':'a'*64,'backend_manifest_sha256':'b'*64,'run_contract_sha256':'c'*64},
            step=1,trust_local_checkpoint=True)
    assert result['audit']['consumed_train_samples']==2
    assert result['audit']['adapter_tensor_count']==1
    assert result['audit']['optimizer_tensor_count']==1
    json.dumps(result)
    state['model']['decoder.adapter.linear_in.weight'][0,0]=float('nan')
    save(state,checkpoint_id=root)
    with pytest.warns(UserWarning), pytest.raises(ValueError,match='nonfinite'):
        c.audit_megatron_checkpoint(root,step=1,trust_local_checkpoint=True)
