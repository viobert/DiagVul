# Explicit training backend patches

[BUILD.md](BUILD.md) reconstructs the audited Bridge/Core source from official
immutable commits and small explicit patches. `source-provenance.json` binds the
upstream archives, original licenses, each changed file and all 984 recovered
source hashes. All patches were applied with zero fuzz and the resulting source
inventories were verified. Licenses are preserved beside the patches.

Use new backend directories. Check each patch and input hash before applying it,
then create a complete backend lock for that installation. The source commands
never download, install or patch dependencies automatically. An existing run's
source tree and manifest must remain unchanged.

`qwen-output-processor-provenance.json` identifies a separate, new execution
compatibility patch. It adds the output hook interface required by supervised-token
SFT while retaining the Qwen decoder and Core postprocessor. Apply it to both new
Bridge stage trees after the recovered-source patch. It does not alter the 984-file
historical inventory or claim that historical runs used this change. Offline tests
exercise the actual patched method and inherited hook; GPU validation remains a
separate run receipt.

`prepartitioned-packed-text-provenance.json` identifies the subsequent explicit
GPT packed-text compatibility patches for Bridge and Core. Apply the Bridge
patch to both new stage trees after the output-processor patch, and the Core
patch to an isolated new Core copy shared by both stages. With
`model.prepartitioned_packed_text=true`, the Qwen wrapper preserves tensors
already partitioned by the GPT loader and their global THD metadata. Local
rotary frequencies reach the existing fused SBHD operator through a temporary
batch-one view; attention and Gated DeltaNet retain the original CP topology.
The actual Qwen attention query/key calls pass the module's CP group through
Bridge's absolute rotary dispatcher to the shared Core implementation only for
this profile. The default VL path and optional FP32 rotation conversion are
preserved. CPU tests execute that full call chain and cover per-rank target
conservation and numerical/gradient equivalence using the licensed original
Transformer Engine reference; actual GPU validation is recorded separately.

The weights-only stage-transition patch is then applied to the separate stage-2 Bridge copy.
The launcher binds its exact resulting setup file and rejects an unaudited
transition. Ordinary resume continues to restore complete training state.

Locally compiled extensions and installed environment versions require a new
installation-specific lock. The source audit does not claim bit-identical
compiled binaries or prove the historical identity of the Qwen mapping change;
those limits are recorded in the provenance and build instructions.
