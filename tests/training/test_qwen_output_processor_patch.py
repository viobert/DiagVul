"""Run the actual patched Qwen forward and Core postprocessor without GPU imports."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

BUNDLE = Path(__file__).parents[2] / 'src/diagvul/resources/patches'
FIXTURES = Path(__file__).parent / 'fixtures/qwen_output_processor'


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_function(source: str, name: str, class_name: str | None = None):
    tree = ast.parse(source)
    body = tree.body
    if class_name:
        body = next(node.body for node in body if isinstance(node, ast.ClassDef) and node.name == class_name)
    node = next(node for node in body if isinstance(node, ast.FunctionDef) and node.name == name)
    # Only annotations are deferred; both real function bodies are unchanged.
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), node], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        'deprecate_inference_params': lambda context, deprecated: context if context is not None else deprecated,
        'InferenceMode': SimpleNamespace(is_active=lambda: False),
        'has_config_logger_enabled': lambda config: False,
    }
    exec(compile(module, '<official-backend-contract-fixture>', 'exec'), namespace)
    return namespace[name]


@pytest.fixture
def patched(tmp_path):
    provenance = json.loads((BUNDLE / 'qwen-output-processor-provenance.json').read_bytes())
    patch = BUNDLE / provenance['patch']['path']
    before = (FIXTURES / 'bridge_text_model.py.txt').read_bytes()
    assert digest(before) == provenance['upstream']['before_sha256']
    assert digest(patch.read_bytes()) == provenance['patch']['sha256']
    assert digest((BUNDLE / 'source-provenance.json').read_bytes()) == provenance['historical_inventory']['sha256']
    for name, record in provenance['test_fixtures'].items():
        assert digest((FIXTURES / name).read_bytes()) == record['sha256']
    target = tmp_path / provenance['upstream']['path']
    target.parent.mkdir(parents=True)
    target.write_bytes(before)
    result = subprocess.run(['patch', '--batch', '--fuzz=0', '--forward', '-p1', '-i', str(patch.resolve())],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'fuzz' not in result.stdout.lower() and 'offset' not in result.stdout.lower()
    assert digest(target.read_bytes()) == provenance['upstream']['after_sha256']
    return target.read_text(), before.decode()


def controlled_model():
    """Stub expensive decoder/projection operations; execute the real parent hook."""
    parent = extract_function((FIXTURES / 'core_postprocess.py.txt').read_text(), '_postprocess')
    trace = {'hidden_states': object(), 'logits': object(), 'loss': object()}
    model = SimpleNamespace(config=SimpleNamespace(sequence_parallel=False, mtp_num_layers=None),
                            mtp_process=False, post_process=True, share_embeddings_and_output_weights=False)

    def preprocess(**kwargs):
        trace['preprocess'] = kwargs
        return kwargs['decoder_input'], object(), object(), object(), object(), None

    def decoder(**kwargs):
        trace['decoder'] = kwargs
        return trace['hidden_states']

    def project(hidden, **kwargs):
        assert hidden is trace['hidden_states']
        trace['projection'] = kwargs
        return trace['logits'], None

    def language_loss(labels, logits):
        trace['language_loss'] = (labels, logits)
        return trace['loss']

    def postprocess(**kwargs):
        trace['postprocess'] = kwargs
        return parent(model, **kwargs)

    model._preprocess = preprocess
    model.decoder = decoder
    model.output_layer = project
    model.compute_language_model_loss = language_loss
    model._scale_logits = lambda logits: logits
    model._postprocess = postprocess
    inputs = {name: object() for name in ('input_ids', 'position_ids', 'attention_mask', 'decoder_input',
        'labels', 'loss_mask', 'inference_context', 'packed_seq_params', 'visual_pos_masks', 'deepstack_visual_embeds')}
    inputs['runtime_gather_output'] = False
    inputs['extra_block_kwargs'] = {'decoder_contract_marker': object()}
    return model, trace, inputs


@pytest.mark.parametrize('with_context', [False, True])
def test_real_qwen_forward_calls_parent_processor_with_identical_context(patched, with_context):
    model, trace, inputs = controlled_model()
    forward = extract_function(patched[0], 'forward', 'Qwen3VLGPTModel')
    context, returned = (object() if with_context else None), object()
    observed = []

    def processor(**kwargs):
        observed.append(kwargs)
        return returned

    output = forward(model, **inputs, output_processor=processor, output_processor_context=context)
    assert output is returned and len(observed) == 1
    assert trace['postprocess']['output_processor'] is processor
    assert trace['postprocess']['output_processor_context'] is context
    assert observed[0]['context'] is context
    assert observed[0]['hidden_states'] is trace['hidden_states']
    assert observed[0]['output_layer'] is model.output_layer
    for name in ('labels', 'loss_mask', 'input_ids', 'position_ids', 'attention_mask',
                 'decoder_input', 'inference_context', 'packed_seq_params', 'runtime_gather_output'):
        assert observed[0][name] is inputs[name]
    for name in ('visual_pos_masks', 'deepstack_visual_embeds'):
        assert trace['decoder'][name] is inputs[name]
    assert trace['decoder']['decoder_contract_marker'] is inputs['extra_block_kwargs']['decoder_contract_marker']
    assert 'projection' not in trace and 'language_loss' not in trace


@pytest.mark.parametrize('explicit_none', [False, True])
def test_none_keeps_original_parent_projection_and_loss_path(patched, explicit_none):
    baseline = extract_function(patched[1], 'forward', 'Qwen3VLGPTModel')
    forward = extract_function(patched[0], 'forward', 'Qwen3VLGPTModel')
    model, trace, inputs = controlled_model()
    assert baseline(model, **inputs) is trace['loss']
    original_projection, original_loss = trace['projection'], trace['language_loss']
    kwargs = {'output_processor': None, 'output_processor_context': None} if explicit_none else {}
    assert forward(model, **inputs, **kwargs) is trace['loss']
    assert trace['postprocess']['output_processor'] is None
    assert trace['postprocess']['output_processor_context'] is None
    assert trace['projection'] == original_projection
    assert trace['language_loss'] == original_loss == (inputs['labels'], trace['logits'])


def test_unpatched_fixture_exhibits_reported_signature_failure(patched):
    forward = extract_function(patched[1], 'forward', 'Qwen3VLGPTModel')
    model, trace, inputs = controlled_model()
    with pytest.raises(TypeError, match="unexpected keyword argument 'output_processor'"):
        forward(model, **inputs, output_processor=lambda **kwargs: None)
    assert 'decoder' not in trace
