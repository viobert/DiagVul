# Reconstruct the audited Bridge/Core source

This bundle reconstructs the recovered importable sources from immutable official
commits. It does not install dependencies, reproduce GPU results, or prove the
original editable checkout history. `source-provenance.json` records every
source-file hash, changed-file before/after hashes, official license origins,
archive hashes, and zero-fuzz patch verification.

- Bridge: NVIDIA-NeMo/Megatron-Bridge `v0.5.0`, commit
  `fcbb6031103d0ca845c1a54d4fee55ecfcca17b6`.
- Core: NVIDIA/Megatron-LM `core_v0.18.0`, commit
  `ba7b5ebce12af60627a80985792a1449ce45f46c`.

Use new source directories and an explicitly selected training environment.
Replace the uppercase paths below before execution. These are preparation
instructions, not actions performed by the provenance audit.

```sh
git clone --no-checkout https://github.com/NVIDIA-NeMo/Megatron-Bridge.git BRIDGE_SOURCE
git -C BRIDGE_SOURCE checkout --detach fcbb6031103d0ca845c1a54d4fee55ecfcca17b6
git clone --no-checkout https://github.com/NVIDIA/Megatron-LM.git CORE_SOURCE
git -C CORE_SOURCE checkout --detach ba7b5ebce12af60627a80985792a1449ce45f46c
patch --batch --fuzz=0 -p1 -d BRIDGE_SOURCE -i /ABSOLUTE/PATCH_BUNDLE/megatron-bridge-v0.5.0-recovered-source.patch
patch --batch --fuzz=0 -p1 -d CORE_SOURCE -i /ABSOLUTE/PATCH_BUNDLE/megatron-core-core_v0.18.0-recovered-source.patch
```

Bridge's two source changes repair token/mask packing and select the dense
Qwen3.5 text-weight prefix. The packing file matches a recovered formal backend
snapshot from 2026-09-12. The Qwen mapping change was already in the backend at
read-only inspection; no older formal-run file was recovered to establish its
historical identity. Do not describe that uncertainty as a new canary patch or
as proven historical equivalence.

Core's source changes are one quote-only version edit, an embedded FSDP version
label change to 0.5.0rc0, and a dev-extra ModelOpt pin to 0.44.0rc5. They are
explicit source differences, not compiler-generated artifacts. Preserve them
when reproducing the recovered source inventory; do not install the entire dev
extra merely because its metadata was preserved.

For the current supervised-token-only SFT execution, also apply the separate
Qwen output-processor compatibility patch to the recovered Bridge tree:

```sh
patch --batch --fuzz=0 --forward -p1 -d BRIDGE_SOURCE -i /ABSOLUTE/PATCH_BUNDLE/megatron-bridge-v0.5.0-qwen-output-processor.patch
```

This new patch makes `Qwen3VLGPTModel.forward` explicitly accept
`output_processor` and `output_processor_context` and pass them unchanged to the
inherited Core postprocessor. It retains the Qwen decoder/deepstack path and
supervised-token-only loss semantics. With no callback, the existing projection
and loss path remains in use. `qwen-output-processor-provenance.json` records the
exact before/after file hashes, patch hash, licenses and offline behavior-test
fixtures. This is a new compatibility revision, not a recovered historical change;
`source-provenance.json` remains the unchanged record of the recovered inventory.
Check both the input hash and patch hash before applying; hash the resulting new
tree in its own backend manifest. Never modify an existing run's tree or lock.

For the explicit GPT SFT packed-text mode, apply the following additional pair
to the same new Bridge tree and an isolated new Core tree:

```sh
patch --batch --fuzz=0 --forward -p1 -d BRIDGE_SOURCE -i /ABSOLUTE/PATCH_BUNDLE/megatron-bridge-v0.5.0-prepartitioned-packed-text.patch
patch --batch --fuzz=0 --forward -p1 -d CORE_SOURCE -i /ABSOLUTE/PATCH_BUNDLE/megatron-core-core_v0.18.0-prepartitioned-packed-text.patch
```

Set `model.prepartitioned_packed_text` explicitly to `true` only when the GPT
packed-batch loader has already partitioned tokens, labels, loss masks and
positions by context-parallel rank. The provider default remains `false`. This
mode rejects vision/inference payloads, incompatible tensor layouts and
unsupported PP/SP/MTP modes. It preserves the local tensors and global cumulative
lengths and prevents the Qwen wrapper from partitioning them a second time.
Only pointwise rotary embedding uses a temporary batch-one SBHD view and the
existing fused Transformer Engine operator with aligned local frequencies;
attention and Gated DeltaNet retain their actual CP process groups and global
THD boundaries. No global frequency table or reconstructed token positions are
introduced. The actual `Qwen3VLSelfAttention` query/key calls pass their
`pg_collection.cp` into Bridge's absolute rotary dispatcher; only this explicit
profile forwards to the shared Core implementation. The optional FP32 rotary
cast and conversion back to the original dtype remain intact. The default VL
route retains its existing fusion restriction and behavior.

`prepartitioned-packed-text-provenance.json` binds both patches and every changed
file's input/output hashes. Apply this Bridge patch to both stage trees and use
the same newly patched Core tree for both stages. Check all hashes before creating
new manifests. The historical inventory stays unchanged. Offline tests execute
the patched methods with the original Transformer Engine CPU reference for the
rotary operation. The full Qwen attention-to-Bridge-to-Core chain is exercised,
including query/key rotation, output gating, real CP-group identity, padded
boundary selection, values and nonuniform-loss gradients for all CP
shards, FP32/BF16, partial/full and interleaved rotary, uneven segments, zero
padding positions and high token positions. Actual CUDA kernels and distributed
training require separate validation receipts; these CPU tests do not establish
GPU acceptance. The bundled reference excerpt retains the upstream license in
`LICENSE.transformer-engine`.

Install the explicitly chosen dependency versions first. To keep the declared
0.5.0/0.18.0 distribution versions, rather than append the surrounding Git commit
suffix, set the upstream-supported version policy before editable installation:

```sh
export NO_VCS_VERSION=1
/ABSOLUTE/TRAIN_ENV/bin/python -m pip install --no-deps -e CORE_SOURCE
/ABSOLUTE/TRAIN_ENV/bin/python -m pip install --no-deps -e BRIDGE_SOURCE
```

Core's `megatron/core/datasets/Makefile` builds `helpers_cpp` from the unchanged
upstream `helpers.cpp`, using Python's ABI extension suffix, pybind11 includes,
and a C++17 compiler. Activate the selected environment so `python3` and
`python3-config` both resolve there, record the compiler and pybind11 versions,
then build before freezing the local backend inventory:

```sh
make -C CORE_SOURCE/megatron/core/datasets
```

The recovered `helpers_cpp.cpython-312-x86_64-linux-gnu.so` has no original compiler
invocation receipt. Its filename is consistent with this rule, but byte-for-byte
binary reproducibility has not been proven. Do not redistribute that binary as
an official artifact; build locally and hash the resulting extension in the new
backend manifest. The manifest then identifies this new build exactly.

For Rich-to-Schema warm start, prepare a **separate Bridge source directory**
from the same pinned commit, apply the Bridge recovered-source patch and the
Qwen output-processor and prepartitioned packed-text compatibility patches above
in that order, then apply the additional stage-2 patch. Use the same newly
patched Core tree as stage 1:

```sh
patch --batch --fuzz=0 -p1 -d STAGE2_BRIDGE_SOURCE -i /ABSOLUTE/PATCH_BUNDLE/megatron-bridge-v0.5.0-peft-weights-only-warm-start.patch
```

The additional patch changes only `src/megatron/bridge/training/setup.py`:
`612cb8396b1576bcf978d98262fff72399e6684378aa7c30c5f9e50b2bf08a80` becomes
`192392ac4b2830bfd882278d82e94f92cb5410dd34ccb7d09c0a9da045664a94`.
Use a separate source lock for that stage and retain the stage-1 source tree and
manifest unchanged. The launcher allows that audited file transition, loads
adapter weights, and requires evidence of fresh optimizer/scheduler/RNG/training
state. It must not reinterpret an ordinary resume as a new training stage.

Finally create and verify the complete LF/Bridge/Core source and environment
manifest with `python -m diagvul.training.backend create` and `verify`. Fill its
source provenance with these immutable commits and the applied patch hashes.
The LLaMA-Factory source and the remaining Python/CUDA dependencies need their
own explicit locks; this bundle does not replace them.
