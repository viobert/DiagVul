# Modeling frozen vulnerability datasets

DiagVul separates dataset preparation, GPU inference, scoring, and training. No
entry point starts a remote connection. Select the intended Conda environment
before invoking any command. Install GPU frameworks into that environment.
CPU contract tests do not require a running model server.

## GPU inference and scoring

`diagvul.modeling.infer` provides GPU inference for binary detection and structured diagnosis.
The three binary reference protocols use A/B, swapped A/B, and VUL/NOVUL labels.
The structured protocol emits a single vulnerability issue with line and CWE
evidence and permits one recorded protocol correction. A frozen recipe binds
the dataset fingerprint, split, sample count, prompt, and task. A local run
binds model identity, hardware allocation, exact software versions, and outputs.

The task and model templates retain versioned schema identifiers and
frozen source fingerprints. Bind a new contract to each imported split using
its actual fingerprint and count in `import.json`. A pre-existing fingerprint
belongs to its original export. The single-issue cohort in the template covers
only a subset of Test. The full fixed-reference protocol covers every vulnerable
function in the selected split.

Make local copies of the two configuration templates and fill in the placeholders.

```bash
mkdir -p configs/modeling/local
cp configs/modeling/examples/current_infer_run.toml.example configs/modeling/local/current_infer_run.toml
cp configs/modeling/examples/model.toml.example configs/modeling/local/model.toml
```

Freeze the existing local model snapshot once. This command reads and hashes
all selected weight shards. It uses only local files.

```bash
python -m diagvul.modeling.infer.model_manifest \
  --model-root /ABSOLUTE/MODEL_DIRECTORY \
  --model-id ORGANIZATION/MODEL --revision IMMUTABLE_REVISION \
  --source OFFICIAL_ACQUISITION_SOURCE \
  --output configs/modeling/local/model.manifest.json
```

Record the printed manifest SHA-256 and exact immutable model/tokenizer
revision in `model.toml`. Set absolute Conda, model, and dataset paths in the
local run. Assign explicit GPUs and retain `DP × TP = number of GPUs`. The
server binds localhost. Source, tokenizer, protocol, process ownership, and
GPU occupancy checks run before the client uses it.

```bash
scripts/modeling/infer/resolve_runtime.sh configs/modeling/local/current_infer_run.toml example-pilot
scripts/modeling/infer/run_inference.sh preflight configs/modeling/local/current_infer_run.toml example-pilot
scripts/modeling/infer/run_inference.sh run configs/modeling/local/current_infer_run.toml example-pilot
```

The source checkout is required for shell orchestration and Git source
provenance. Installed Python scoring modules resolve packaged reference assets
without depending on the current directory. The shell entry also supports
`start`, `status`, `infer`, `stop`, `start-resume`, `infer-resume`, and `run-resume`.
Resume validates the recorded contract and durable artifacts. Use a new run ID
for a changed contract. No truncation or label-to-probability substitution is
introduced. Formal binary metrics include observed probability metrics only
when the required model scores exist.

```bash
diagvul evaluate-binary --help
diagvul evaluate-structured --help
python -m diagvul.modeling.eval.fresh_cve_structured --help
```

The Fresh-CVE structured evaluator takes an explicit dataset contract, cohort,
and project root. It preserves the original validators and SVS-v2 formula,
while deriving dataset identity and cohort size from the supplied locks. It
uses runtime exceptions for contract failures, including under `python -O`.

For the current paper, use `diagvul evaluate-structured-fixed` with an explicitly
hash-bound configuration, project resource root and unused output directory.

```bash
diagvul evaluate-structured-fixed --config /ABSOLUTE/EVALUATION.json \
  --config-sha256 CONFIG_SHA256 --project-root /ABSOLUTE/BUNDLE_RESOURCE_ROOT \
  --output /ABSOLUTE/NEW_SCORES
```

Copy `configs/modeling/examples/fixed_reference_evaluation.json.example` into
ignored local configuration and replace every placeholder. Dataset `rows` is
the full split size, not just the scored vulnerability cohort. List every active
file across every split declared by the DatasetDict, and add each original
prediction bundle exactly once. GPU bundle contracts retain their TOML format.

The configuration binds the dataset file inventory, graph, fixed-reference ledger
and ground truth, optional reviewed ambiguity decisions, and one or more original
GPU prediction/metadata/contract bundles. Every bundle retains its original
validation and model identity. The merged predictions must cover the fixed
population exactly once, including the multi-issue supplement. Scoring uses the
same implementation as API inference and publishes metrics, per-sample scores
and a manifest only after all input hashes are rechecked. The old single-issue
evaluator remains explicit historical behavior and cannot substitute for this
paper profile. Evaluation does not launch a GPU model.

### Single-run diagnosis metrics

Select one fixed issue per function using [the public reference map](reference/README.md).
A valid, eligible VUL response scores one for diagnosis if a predicted line
matches a root cause of that issue and the first predicted CWE equals its
primary CWE. A sink or context match alone earns no diagnosis credit.
Invalid, NOVUL and unmatched responses score zero. Unresolved ambiguity
requires a review bound to the prediction. The denominator is all vulnerable
functions in the partition.

The fixed evaluator writes `diagnosis_rate` in the primary metrics and a 0/1
indicator in each scored record. To compute DR at the 1% and 5% false-positive
budgets, supply the fixed evaluator's output directory to
`diagvul evaluate-binary --diagnosis-dir DIR` along with the matching binary
prediction file, metadata and contract. Use the same model, partition and
inference replicate in both tasks. The evaluator checks the model manifest,
dataset fingerprint, partition, audit digest, IDs and dataset positions.
Select the replicate explicitly when multiple runs share the same model.

At each budget, the evaluator maximizes TPR over complete groups of equal
scores and breaks ties in favor of the lower FPR. The same threshold gates
the diagnosis hits. Both TPR and DR divide by all vulnerable examples.
Scores in output JSON are fractions. Class scores are required for threshold
metrics. Each invocation scores one run.

## Training inputs

The single-stage recipes are `binary` (Label only), `rich` (FG w/ Expl.) and
`schema` (FG w/o Expl.). Table 4 compares these with the two-stage strategies
`binary_to_binary_balanced`, `binary_to_schema_balanced` and
`rich_to_schema_balanced`. The last is DiagVul-FT. The auxiliary natural-ratio
control has its own explicit key. The [selection guide](selection/README.md)
distinguishes original training populations and the 22,824-example reconstruction.
Validation and test partitions cannot enter the training launcher.

The included Megatron configuration targets Qwen3.5-9B. The Llama-3.1-8B
experiment has its training populations and settings recorded in
[experiments.json](selection/experiments.json). It requires its own backend
and tokenizer configuration. The Qwen-specific runtime patch applies to Qwen.

The paper recipe uses Qwen3.5-9B, BF16, LoRA rank 16/alpha 32/dropout 0.05,
114,064-token packs, assistant-only loss, thinking disabled, and TP2/CP4/DP1
on eight explicitly selected GPUs. Two epochs per stage are the paper setting.
Three-epoch direct runs are accepted only as explicit historical schedules.
An old checkpoint keeps its actual dataset and epoch identity.

The following commands enforce the input checks at each stage.

| Stage | Command | Contract |
| --- | --- | --- |
| Import a public release | `diagvul prepare-training import-public` | Exact four-split package inventory, per-file hashes and published row identities. |
| Freeze source | `diagvul prepare-training freeze-source` | Active dataset files and split identity. |
| Prepare targets | `diagvul prepare-training prepare --recipe rich\|schema\|binary` | Source/prompt hashes, message and row lineage. |
| Select second stage | `python -m diagvul.training.stage2` | Ordered selection from the complete binary or schema recipe. |
| Lock backend | `python -m diagvul.training.backend create` | Complete LF/Bridge/Core source, licenses and installed versions. |
| Token audit / packing | `python -m diagvul.training.packing preflight` / `pack` | No truncation, exact masks, all source rows accounted for. |
| Base conversion / adapter export | `python -m diagvul.training.bridge --request …` | Explicit action, model/backend hashes, selected checkpoint and new output. |
| Training | `diagvul train plan` / `run --request …` | Full dataset/model/backend/packing/configuration locks. |
| Resume | `diagvul train resume --request …` | Original run contract and explicit checkpoint hashes, full state continuity. |
| Checkpoint verification | `python -m diagvul.training.checkpoint verify` | Weight, optimizer, scheduler, RNG and training-state integrity. |

Import the four partitions before preparing supervision.

```bash
diagvul prepare-training import-public --package /ABSOLUTE/PUBLIC_PACKAGE \
  --checksums-sha256 SHA256_OF_SHA256SUMS --missing-project empty-string --output-root /ABSOLUTE/NEW_IMPORT
```

A null project is rejected unless `--missing-project empty-string` is explicitly
selected. That policy preserves a row's original null indicator and records
conversion counts. `validation` maps to `valid`. `test` and `test-fresh` remain
separate evaluation splits and cannot enter training.

The publication SHA-256 and (split, ID) identify an imported record.
Use the public ID list for the RQ2 reconstruction. When one physical line
has multiple roles, the converter lists its location once and preserves each
distinct role and rationale in the rich target. Repeating the same role on
one line is an error.

Each command's `--help` lists required arguments. Copy
`configs/training/{backend.spec.json,megatron_114k.yaml,extra.json,run.json}.example`
into ignored local configuration and replace every placeholder. Paths are explicit
absolute local paths. Model acquisition, framework installation and backend
patching are separate preparation operations. These commands never download or
modify dependencies automatically.

Pack with the recorded `qwen3_5_nothink` template, size 114064, padding multiple 8,
seed 42 and `first_fit_shuffle`. Compute checkpoint interval as
`ceil(pack_rows / 2)` and total steps as `ceil(pack_rows * epochs / 2)` using the
packing audit. Choose warmup explicitly. The direct template uses learning rate
0.0001. The recovered second stages use 0.00005. Placeholder schedule strings
deliberately fail until supplied. `plan` validates the exact intended contract
before `run` checks device occupancy and starts the worker.

Each second stage initializes from its specified epoch-two checkpoint.
The request additionally binds `stage1_checkpoint_manifest` and
`stage1_run_contract`, with their SHA-256 values. It loads adapter weights and
starts new optimizer/scheduler/RNG/TrainState. Ordinary resume restores those
states. The stage transition permits only the recovered audited Bridge
`training/setup.py` change relative to the stage-1 source lock. An arbitrary
framework update or silent warm-start fallback is refused. The reviewed patches,
official immutable Bridge/Core commits and exact before/after hashes are under
`resources/patches`. Their build instructions reproduce all 984 recovered source
files. Apply the additional warm-start patch only to a separate Bridge copy
before freezing that copy. Compiled extensions need a local build and new lock.
The Qwen mapping patch's earlier historical-run identity remains unproven.

Environment versions are bound to the selected Python interpreter's installation
metadata. Source-tree metadata must not replace that identity when source import
roots are activated. The source trees retain their separate complete file hashes.
Missing or ambiguous installed distribution records fail explicitly.
The CUDA 12 paper-backend template also locks Flash Attention, Triton, both FLA
distributions and the Transformer Engine compiled distributions. These packages
provide operators used by the selected attention and gated-delta layers. Locking
only their parent framework does not lock their installed versions. Gradient
accumulation fusion is explicitly disabled in training, conversion and export.
Installing Apex must not silently change that policy. Upstream may still log its
earlier capability check before applying the explicit training override. The two FLA
distributions share the `fla` namespace, so both are listed. Freeze the complete
template in each new environment. Existing manifests are never expanded in place.

The packed pure-text recipe explicitly enables `model.prepartitioned_packed_text`.
The data entry has already partitioned tokens, labels, masks and positions across
context-parallel ranks. The compatible Qwen backend must preserve that layout
and global sequence boundaries instead of partitioning them a second time. Apply
the separately documented backend patches before freezing a new environment.
An existing run cannot gain this contract by rewriting its manifest.
Planning checks the reviewed Bridge/Core interface hashes before scanning model
weights. Setting the flag on an unpatched backend is rejected. New upstream
implementations require an explicit compatibility review and a new source lock.

Successful process exit alone is insufficient. Completion requires finite loss
and gradient records, no skipped/NaN iterations, an audited final distributed
checkpoint, and the expected initialization or stage reset. Failed attempts keep
separate evidence. A new run rejects occupied outputs and resume refuses later
checkpoints that would be overwritten. Export is a separate single-process PEFT
operation bound to one selected checkpoint and its frozen base model.
