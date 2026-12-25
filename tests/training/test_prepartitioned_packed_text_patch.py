"""Offline execution of patched upstream methods and the original TE CPU oracle."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import subprocess
import textwrap
from types import MethodType, SimpleNamespace

import pytest
import torch

BUNDLE = Path(__file__).parents[2] / 'src/diagvul/resources/patches'
FIXTURES = Path(__file__).parent / 'fixtures/prepartitioned_packed_text'


def functions(source, names, namespace=None):
    source = textwrap.dedent(source)
    tree = ast.parse(source)
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in selected} == set(names)
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), *selected], type_ignores=[])
    ast.fix_missing_locations(module)
    env = {'torch': torch, **(namespace or {})}
    exec(compile(module, '<licensed-upstream-contract-fixture>', 'exec'), env)
    return env


def cp_indices(lengths, rank, cp=4):
    chunks, start = [], 0
    for length in lengths:
        half = length // (2 * cp)
        chunks.extend([torch.arange(start + rank * half, start + (rank + 1) * half),
                       torch.arange(start + (2 * cp - rank - 1) * half, start + (2 * cp - rank) * half)])
        start += length
    return torch.cat(chunks)


def population():
    lengths = [16, 40, 8]  # First shorter than second; last is masked trailing padding.
    positions = torch.cat([torch.arange(16), torch.arange(40), torch.zeros(8, dtype=torch.long)])
    mask = torch.zeros(64); mask[14:16] = 1; mask[54:56] = 1
    return lengths, positions, mask, torch.tensor([0, 16, 56, 64], dtype=torch.int32)


@pytest.fixture(scope='module')
def patched(tmp_path_factory):
    folder = tmp_path_factory.mktemp('upstream-patches')
    provenance = json.loads((BUNDLE / 'prepartitioned-packed-text-provenance.json').read_bytes())
    digest = lambda data: hashlib.sha256(data).hexdigest()
    for name, entry in provenance['test_fixtures'].items():
        assert digest((FIXTURES / name).read_bytes()) == entry['sha256']
    assert digest((BUNDLE / 'source-provenance.json').read_bytes()) == provenance['historical_inventory']['sha256']
    mapping = {'qwen35_vl_provider.py': 'bridge_provider_fields.py.txt',
               'model.py': 'bridge_model_forward.py.txt', 'rope_utils.py': 'core_rope_dispatch.py.txt',
               'attention.py': 'bridge_attention_forward.py.txt', 'rope.py': 'bridge_absolute_rope.py.txt'}
    result = {}
    for component, patch in provenance['patches'].items():
        tree = folder / component; tree.mkdir()
        for path in patch['files']:
            target = tree / path; target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((FIXTURES / mapping[Path(path).name]).read_bytes())
        patch_path = BUNDLE / patch['path']
        assert digest(patch_path.read_bytes()) == patch['sha256']
        completed = subprocess.run(['patch', '--batch', '--fuzz=0', '--forward', '-p1', '-i', str(patch_path.resolve())],
                                   cwd=tree, capture_output=True, text=True)
        assert completed.returncode == 0, completed.stdout + completed.stderr
        assert 'fuzz' not in completed.stdout.lower()
        for path in patch['files']:
            result[Path(path).name] = (tree / path).read_text()
    # The fixtures are exact source regions, so hunk line offsets are expected.
    # Full-file zero-fuzz before/after hashes are recorded in the provenance.
    return result


def te_reference():
    return functions((FIXTURES / 'te_rope_reference.py.txt').read_text(),
                     ['_rotate_half', '_apply_rotary_pos_emb_base'])['_apply_rotary_pos_emb_base']


def rope_module(cp, rot_dim):
    methods = functions((FIXTURES / 'qwen_rope_methods.py.txt').read_text(), ['forward', 'apply_interleaved_mrope'],
                        {'get_pos_emb_on_this_cp_rank': lambda *args: pytest.fail('Already local positions were split again')})
    obj = SimpleNamespace(inv_freq=torch.linspace(1.0, 0.1, rot_dim // 2), cp_group=cp,
                          is_thd_format=True, seq_len_interpolation_factor=None, mrope_section=[1, 1, 1])
    obj.apply_interleaved_mrope = MethodType(methods['apply_interleaved_mrope'], obj)
    obj.forward = MethodType(methods['forward'], obj)
    return obj


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('rot_dim', [4, 8])
@pytest.mark.parametrize('interleaved', [False, True])
@pytest.mark.parametrize('position_offset', [0, 100000])
def test_local_fused_dispatch_matches_te_reference_values_and_noninvariant_gradients(patched, dtype, rot_dim, interleaved, position_offset):
    reference = te_reference(); calls = []
    def fused(t, freqs, *, interleaved):
        calls.append((t.shape, freqs.shape))
        return reference(t, freqs, tensor_format='sbhd', interleaved=interleaved)
    env = functions(patched['rope_utils.py'], ['apply_rotary_pos_emb'], {
        'fused_apply_rotary_pos_emb': fused,
        'fused_apply_rotary_pos_emb_thd': lambda *args, **kwargs: pytest.fail('Local frequencies sent to global THD lookup'),
    })
    dispatch = env['apply_rotary_pos_emb']
    lengths, positions, mask, cu = population()
    positions[:56] += position_offset  # High positions with trailing padding still at zero.
    config = SimpleNamespace(prepartitioned_packed_text=True, apply_rope_fusion=True,
                             multi_latent_attention=False, rotary_interleaved=interleaved)
    torch.manual_seed(7)
    values = torch.randn(64, 2, 8, dtype=dtype)
    weights = torch.linspace(-0.7, 1.3, values.numel()).reshape(values.shape)
    global_input = values.clone().requires_grad_()
    global_rope = rope_module(SimpleNamespace(size=lambda: 1), rot_dim)
    global_freqs = global_rope.forward(positions.unsqueeze(0), [1, 1, 1])
    expected = reference(global_input.unsqueeze(1), global_freqs, interleaved=interleaved).squeeze(1)
    # A nonuniform weighted linear objective detects wrong rotations; squared norm cannot.
    (expected.float() * weights).sum().backward()
    expected_masked_objective = (expected.detach().float() * weights * mask[:, None, None]).sum()
    observed_masked_objective = torch.zeros(())
    for rank in range(4):
        cp = SimpleNamespace(size=lambda: 4, rank=lambda: rank)
        index = cp_indices(lengths, rank)
        local_input = values[index].clone().requires_grad_()
        local_rope = rope_module(cp, rot_dim)
        local_freqs = local_rope.forward(positions[index].unsqueeze(0), [1, 1, 1])
        observed = dispatch(local_input, local_freqs, config, cu_seqlens=cu, cp_group=cp)
        torch.testing.assert_close(observed, expected.detach()[index], rtol=0, atol=0)
        (observed.float() * weights[index]).sum().backward()
        torch.testing.assert_close(local_input.grad, global_input.grad[index], rtol=0, atol=0)
        observed_masked_objective += (observed.detach().float() * weights[index] * mask[index, None, None]).sum()
    torch.testing.assert_close(observed_masked_objective, expected_masked_objective, rtol=1e-5, atol=1e-5)
    assert calls == [(torch.Size([16, 1, 2, 8]), torch.Size([16, 1, 1, rot_dim]))] * 4


def model_methods(patched):
    source = patched['model.py']
    start = source.index('    def _forward_prepartitioned_packed_text(')
    return functions(source[start:], ['_forward_prepartitioned_packed_text', 'forward'])


def model_fixture(patched, rank=0):
    methods = model_methods(patched); lengths, positions, mask, cu = population()
    cp = SimpleNamespace(size=lambda: 4, rank=lambda: rank)
    local = cp_indices(lengths, rank)
    args = {'input_ids': (torch.arange(64)[local] + 100).unsqueeze(0),
            'position_ids': positions[local].unsqueeze(0), 'labels': (torch.arange(64)[local] + 101).unsqueeze(0),
            'loss_mask': mask[local].unsqueeze(0), 'packed_seq_params': SimpleNamespace(qkv_format='thd',
                cu_seqlens_q=cu, cu_seqlens_kv=cu, cu_seqlens_q_padded=None, cu_seqlens_kv_padded=None)}
    trace = {}
    class Language:
        def __init__(self): self.rotary_pos_emb = SimpleNamespace(is_thd_format=False)
        def embedding(self, **kwargs):
            trace['embedding'] = kwargs
            return kwargs['input_ids'].T.unsqueeze(-1).float()
        def __call__(self, **kwargs):
            assert self.rotary_pos_emb.is_thd_format is True
            trace['language'] = kwargs
            return kwargs['loss_mask']
    model = SimpleNamespace(config=SimpleNamespace(prepartitioned_packed_text=True, sequence_parallel=False,
            pipeline_model_parallel_size=1, mtp_num_layers=None), pre_process=True, post_process=True,
            use_dist_train=False, pg_collection=SimpleNamespace(cp=cp), language_model=Language(),
            image_token_id=100000, video_token_id=100001, vision_start_token_id=100002)
    model._forward_prepartitioned_packed_text = MethodType(methods['_forward_prepartitioned_packed_text'], model)
    return methods['forward'], model, args, trace


def test_wrapper_preserves_all_cp_shards_targets_positions_and_metadata(patched):
    lengths, positions, mask, cu = population()
    seen = []
    for rank in range(4):
        forward, model, args, trace = model_fixture(patched, rank)
        marker, context = object(), object()
        assert forward(model, **args, output_processor=marker, output_processor_context=context) is args['loss_mask']
        for name in ('input_ids', 'position_ids', 'labels', 'loss_mask', 'packed_seq_params'):
            assert trace['language'][name] is args[name]
        assert trace['language']['output_processor'] is marker
        assert trace['language']['output_processor_context'] is context
        assert model.language_model.rotary_pos_emb.is_thd_format is False
        torch.testing.assert_close(trace['embedding']['input_ids'], args['input_ids'], rtol=0, atol=0)
        seen.append((cp_indices(lengths, rank), args))
    for name, expected in [('input_ids', torch.arange(64) + 100), ('labels', torch.arange(64) + 101),
                           ('position_ids', positions), ('loss_mask', mask)]:
        reconstructed = torch.empty_like(expected)
        for index, args in seen: reconstructed[index] = args[name].squeeze(0)
        assert torch.equal(reconstructed, expected)
    assert sum(args['loss_mask'].sum().item() for _, args in seen) == mask.sum().item()


@pytest.mark.parametrize('failure', ['vision', 'position_missing', 'local_shape', 'cu_mismatch', 'mode', 'flag', 'modality_token'])
def test_wrapper_rejects_incompatible_explicit_contract(patched, failure):
    forward, model, args, trace = model_fixture(patched)
    if failure == 'vision': args['pixel_values'] = torch.zeros(1)
    elif failure == 'position_missing': args['position_ids'] = None
    elif failure == 'local_shape': args['labels'] = args['labels'][:, :-1]
    elif failure == 'cu_mismatch': args['packed_seq_params'].cu_seqlens_q = torch.tensor([0, 16, 48], dtype=torch.int32)
    elif failure == 'mode': model.config.sequence_parallel = True
    elif failure == 'flag': model.config.prepartitioned_packed_text = 'true'
    elif failure == 'modality_token': args['input_ids'][0, 0] = model.image_token_id
    with pytest.raises(ValueError): forward(model, **args)
    assert not trace and model.language_model.rotary_pos_emb.is_thd_format is False


def test_wrapper_restores_rotary_state_on_failure_and_default_provider_is_false(patched):
    forward, model, args, trace = model_fixture(patched)
    class Failure:
        rotary_pos_emb = SimpleNamespace(is_thd_format=False)
        embedding = staticmethod(lambda **kwargs: torch.zeros(16, 1, 1))
        def __call__(self, **kwargs): raise RuntimeError('controlled decoder failure')
    model.language_model = Failure()
    with pytest.raises(RuntimeError, match='controlled decoder'): forward(model, **args)
    assert model.language_model.rotary_pos_emb.is_thd_format is False
    tree = ast.parse(patched['qwen35_vl_provider.py'])
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
    field = next(n for n in cls.body if isinstance(n, ast.AnnAssign) and n.target.id == 'prepartitioned_packed_text')
    assert ast.literal_eval(field.value) is False


def test_default_core_path_still_dispatches_to_original_thd_kernel(patched):
    sentinel, calls = object(), []
    def original(*args, **kwargs): calls.append((args, kwargs)); return sentinel
    dispatch = functions(patched['rope_utils.py'], ['apply_rotary_pos_emb'], {
        'fused_apply_rotary_pos_emb': None, 'fused_apply_rotary_pos_emb_thd': original})['apply_rotary_pos_emb']
    config = SimpleNamespace(apply_rope_fusion=True, rotary_interleaved=False)
    t, freqs, cu = torch.zeros(16, 2, 8), torch.zeros(40, 1, 1, 4), population()[3]
    cp = SimpleNamespace(size=lambda: 4, rank=lambda: 3)
    assert dispatch(t, freqs, config, cu_seqlens=cu, cp_group=cp) is sentinel
    assert calls[0][1] == {'cp_size': 4, 'cp_rank': 3, 'interleaved': False}


def test_core_rejects_global_frequency_table_in_local_mode(patched):
    dispatch = functions(patched['rope_utils.py'], ['apply_rotary_pos_emb'], {
        'fused_apply_rotary_pos_emb': lambda *args, **kwargs: pytest.fail('Invalid layout reached kernel'),
        'fused_apply_rotary_pos_emb_thd': None})['apply_rotary_pos_emb']
    config = SimpleNamespace(prepartitioned_packed_text=True, apply_rope_fusion=True,
                             multi_latent_attention=False, rotary_interleaved=False)
    with pytest.raises(ValueError, match='aligned local'):
        dispatch(torch.zeros(16, 2, 8), torch.zeros(64, 1, 1, 4), config,
                 cu_seqlens=population()[3], cp_group=SimpleNamespace(size=lambda: 4))


def test_wrapper_preserves_padded_and_actual_cumulative_metadata(patched):
    forward, model, args, trace = model_fixture(patched)
    params = args['packed_seq_params']
    padded = params.cu_seqlens_q
    actual = torch.tensor([0, 13, 50, 51], dtype=torch.int32)
    params.cu_seqlens_q = actual
    params.cu_seqlens_kv = actual
    params.cu_seqlens_q_padded = padded
    params.cu_seqlens_kv_padded = padded
    snapshot_actual, snapshot_padded = actual.clone(), padded.clone()
    forward(model, **args)
    assert trace['language']['packed_seq_params'] is params
    assert params.cu_seqlens_q is actual and params.cu_seqlens_kv is actual
    assert params.cu_seqlens_q_padded is padded and params.cu_seqlens_kv_padded is padded
    assert torch.equal(actual, snapshot_actual) and torch.equal(padded, snapshot_padded)


def test_default_vl_forward_retains_original_body_after_explicit_guard(patched):
    original = (FIXTURES / 'bridge_model_forward.py.txt').read_text()
    def forward_node(source):
        source = source[source.index('    def forward('):]
        return next(n for n in ast.parse(textwrap.dedent(source)).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'forward')
    before, after = forward_node(original), forward_node(patched['model.py'])
    assert ast.dump(before.args) == ast.dump(after.args)
    # Only a strict false-by-default guard precedes the complete original body.
    assert len(after.body) == len(before.body) + 3
    assert ast.dump(after.body[0]) == ast.dump(before.body[0])
    assert [ast.dump(n) for n in after.body[4:]] == [ast.dump(n) for n in before.body[1:]]


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('interleaved', [False, True])
@pytest.mark.parametrize('rotate_in_fp32', [False, True])
def test_actual_qwen_attention_bridge_core_chain_values_gradients_group_and_gate(
        patched, dtype, interleaved, rotate_in_fp32):
    reference = te_reference()
    lengths, positions, mask, padded_cu = population()
    positions[:56] += 100000
    actual_cu = torch.tensor([0, 13, 50, 51], dtype=torch.int32)
    config = SimpleNamespace(prepartitioned_packed_text=True, apply_rope_fusion=True,
        apply_rotary_pos_emb_in_fp32=rotate_in_fp32, multi_latent_attention=False,
        rotary_interleaved=interleaved, no_rope_freq=None, flash_decode=False,
        attention_output_gate=True)
    torch.manual_seed(11)
    originals = [torch.randn(64, 1, 2, 8, dtype=dtype) for _ in range(3)]
    global_inputs = [x.clone().requires_grad_() for x in originals]
    global_freqs = rope_module(SimpleNamespace(size=lambda: 1), 4).forward(positions.unsqueeze(0), [1, 1, 1])
    def rotate(x, freqs):
        result = reference(x.float() if rotate_in_fp32 else x, freqs, interleaved=interleaved)
        return result.to(x.dtype) if rotate_in_fp32 else result
    global_q, global_k = [rotate(x, global_freqs) for x in global_inputs[:2]]
    gate = torch.linspace(-1, 1, 64 * 16).reshape(64, 1, 16).to(dtype)
    expected = (global_q + 2 * global_k + global_inputs[2]).reshape(64, 1, 16) * gate.sigmoid() * 0.7
    weights = torch.linspace(-0.3, 1.7, expected.numel()).reshape(expected.shape)
    (expected.float() * weights).sum().backward()
    for rank in range(4):
        cp = SimpleNamespace(size=lambda: 4, rank=lambda: rank)
        indices = cp_indices(lengths, rank)
        local_inputs = [x[indices].clone().requires_grad_() for x in originals]
        freqs = rope_module(cp, 4).forward(positions[indices].unsqueeze(0), [1, 1, 1])
        params = SimpleNamespace(qkv_format='thd', cu_seqlens_q=actual_cu, cu_seqlens_kv=actual_cu,
                                 cu_seqlens_q_padded=padded_cu, cu_seqlens_kv_padded=padded_cu)
        calls, fused_calls, gate_calls = [], [], []
        def fused(t, f, *, interleaved):
            fused_calls.append((t.shape, f, t.dtype))
            return reference(t, f, interleaved=interleaved)
        core = functions(patched['rope_utils.py'], ['apply_rotary_pos_emb'], {
            'fused_apply_rotary_pos_emb': fused,
            'fused_apply_rotary_pos_emb_thd': lambda *a, **k: pytest.fail('Wrong global THD frequency lookup'),
        })['apply_rotary_pos_emb']
        def shared_core(t, f, conf, *, cu_seqlens, cp_group):
            assert cp_group is cp and cu_seqlens is padded_cu and conf is config
            calls.append((t, f, cu_seqlens, cp_group))
            return core(t, f, conf, cu_seqlens=cu_seqlens, cp_group=cp_group)
        absolute = functions(patched['rope.py'], ['apply_rotary_pos_emb_absolute'], {
            'apply_rotary_pos_emb': shared_core,
            '_apply_rotary_pos_emb_bshd': lambda *a, **k: pytest.fail('Explicit profile reached old unfused route'),
        })['apply_rotary_pos_emb_absolute']
        source = patched['attention.py']; source = source[source.index('    def forward('):]
        forward = functions(source, ['forward'], {
            'apply_rotary_pos_emb_absolute': absolute,
            'deprecate_inference_params': lambda context, old: context,
            'nvtx_range_push': lambda **k: None, 'nvtx_range_pop': lambda **k: None,
        })['forward']
        def attention(q, k, v, attention_mask, **kwargs):
            assert kwargs['packed_seq_params'] is params
            assert attention_mask is None
            return q + 2 * k + v
        def output_gate(output, g):
            gate_calls.append(g)
            return output * g.sigmoid()
        model = SimpleNamespace(config=config, layer_number=1, training=True,
            # This is the actual locked Core constructor field. The stale
            # model_comm_pgs name from Bridge dynamic inference is deliberately absent.
            pg_collection=SimpleNamespace(cp=cp), checkpoint_core_attention=False,
            get_query_key_value_tensors=lambda *a, **k: (*local_inputs, gate[indices]),
            _adjust_key_value_for_inference=lambda ctx, q, k, v, rope, *a: (q, k, v, rope, None, None),
            core_attention=attention, _apply_output_gate=output_gate,
            linear_proj=lambda output: (output * 0.7, None))
        observed, bias = forward(model, hidden_states=torch.zeros(16, 1, 16), attention_mask=None,
                                 rotary_pos_emb=(freqs, freqs), packed_seq_params=params)
        assert bias is None and len(gate_calls) == 1 and len(calls) == len(fused_calls) == 2
        assert all(f is freqs for _, f, _, _ in calls)
        assert all(shape == torch.Size([16, 1, 2, 8]) for shape, _, _ in fused_calls)
        assert all(d == (torch.float32 if rotate_in_fp32 else dtype) for _, _, d in fused_calls)
        torch.testing.assert_close(observed, expected.detach()[indices], rtol=0, atol=0)
        (observed.float() * weights[indices]).sum().backward()
        for local, global_ in zip(local_inputs, global_inputs):
            torch.testing.assert_close(local.grad, global_.grad[indices], rtol=0, atol=0)
        assert params.cu_seqlens_q is actual_cu and params.cu_seqlens_q_padded is padded_cu


@pytest.mark.parametrize('bad_flag', ['true', 1, None])
def test_bridge_absolute_rejects_non_boolean_profile(patched, bad_flag):
    absolute = functions(patched['rope.py'], ['apply_rotary_pos_emb_absolute'])['apply_rotary_pos_emb_absolute']
    with pytest.raises(ValueError, match='explicit boolean'):
        absolute(torch.zeros(16, 2, 8), torch.zeros(16, 1, 1, 4),
                 SimpleNamespace(prepartitioned_packed_text=bad_flag), cp_group=object())


def test_bridge_absolute_requires_attention_cp_group_in_explicit_profile(patched):
    absolute = functions(patched['rope.py'], ['apply_rotary_pos_emb_absolute'])['apply_rotary_pos_emb_absolute']
    with pytest.raises(ValueError, match='explicit CP group'):
        absolute(torch.zeros(16, 2, 8), torch.zeros(16, 1, 1, 4),
                 SimpleNamespace(prepartitioned_packed_text=True))


@pytest.mark.parametrize('thd', [False, True])
@pytest.mark.parametrize('rotate_in_fp32', [False, True])
def test_bridge_absolute_default_vl_path_matches_original_and_still_rejects_fusion(patched, thd, rotate_in_fp32):
    reference, trace = te_reference(), []
    def original_bshd(t, freqs, *, rotary_interleaved):
        trace.append((t.dtype, t.shape))
        return reference(t, freqs, interleaved=rotary_interleaved)
    namespace = {'_apply_rotary_pos_emb_bshd': original_bshd,
                 'apply_rotary_pos_emb': lambda *a, **k: pytest.fail('Default VL reached new Core route')}
    names = ['apply_rotary_pos_emb_absolute', 'apply_rotary_pos_emb_thd_absolute']
    actual = functions(patched['rope.py'], names, namespace)['apply_rotary_pos_emb_absolute']
    original = functions((FIXTURES / 'bridge_absolute_rope.py.txt').read_text(), names, namespace)['apply_rotary_pos_emb_absolute']
    config = SimpleNamespace(prepartitioned_packed_text=False, apply_rope_fusion=False,
                             apply_rotary_pos_emb_in_fp32=rotate_in_fp32, rotary_interleaved=False)
    t, freqs = torch.randn(16, 1, 2, 8, dtype=torch.bfloat16), torch.randn(16, 1, 1, 4)
    if thd: t = t.squeeze(1)
    cu = population()[3] if thd else None
    torch.testing.assert_close(actual(t, freqs, config, cu, cp_group=object()), original(t, freqs, config, cu), rtol=0, atol=0)
    assert trace[0] == trace[1]
    config.apply_rope_fusion = True
    with pytest.raises(AssertionError, match='not supported'):
        actual(t, freqs, config, cu, cp_group=object())
