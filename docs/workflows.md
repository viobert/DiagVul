# Workflow contracts

## Data processing

Official benchmark adapters cover BenchVul, BigVul, CASTLE, CrossVul, CVEfixes,
Devign, DiverseVul, RealVul, ReposVul, REVEAL, SecVulEval and SVEN. Acquire original
releases separately, configure `DIAGVUL_DATA_ROOT`, and integrate through
`diagvul data build-source`, `build-sources`, and `merge`. Source IDs, initial
labels and available evidence remain attached to each row.

The preprocessing pipeline has four stages.

1. Reject unreliable lexical input, normalize comments/format while preserving
   tokens and line mappings, and retain GPT-2 lengths from 100 to 100,000 tokens.
2. Type-1 canonical token hashes select representatives before syntax-quality
   checks. Parse quality treats vulnerable and non-vulnerable samples differently.
3. Type-2 uses consistent renaming, then uniform replacement within each label.
4. Type-3 uses MinHash/LSH candidates and same-label removal, with similarity
   thresholds 0.95 for vulnerability and 0.88 for non-vulnerability and a minimum
   length ratio of 0.90. Removed-to-kept mappings preserve split-grouping evidence.

`diagvul data process --help` exposes the integrated recipe from a merged public
dataset to a processed dataset. All intermediate data, reports and lineage live
in a new output root. Individual clean/dedup commands remain available for
inspection and explicitly reviewed application.

## Fresh CVE collection

Freeze the collection window, official CVE List snapshot, request policy and new
output root. `diagvul collect acquire` stores metadata, commits, patches and
before/after blobs with hashes and coverage gaps. `diagvul collect rollup` combines
completed acquisitions into the frozen logical input for `build-candidates`.
Candidate construction uses complete syntactic blocks, direct same-file
dependencies and the reviewed non-vulnerability exclusion neighborhood.
`audit-acquisition` and `audit-candidates` provide explicit deeper inspection.
`review build` and `review validate` prepare and check human review. All these
commands are installed with the package. Superseded script entry points are removed.
Review precedes annotation. Unavailable evidence cannot become a negative label.

New outputs are checked while constructing them and published atomically. They
are not immediately read and hashed again in full. Reusing completed outputs or
resuming a run still validates the saved state. Explicit audits remain available.

The old strict function-pair `collect` and `prepare-src` pilots are retired.
Current shared extraction, schema, loading and rendering live in
`collection/source`. Fresh candidates have a separate collection and evaluation
contract and must not be folded into the public-data training population.

## Collaborative annotation

| Paper component | Executable owner | Acceptance boundary |
| --- | --- | --- |
| Vulnerability Grounding | `annotate/subgraphs/grounding.py` | Code-only and context evidence are reconciled before localization. |
| Iterative Localization | `annotate/subgraphs/localization.py`, `annotate/repair/` | Localize, patch, review. Feedback returns to patching or localization, for at most four rounds. |
| CWE Retrieval & Validation | `annotate/subgraphs/classification.py`, `annotate/cwe/` | BM25 and embeddings, rank fusion, one-hop graph expansion, reranking and blinded candidate validation. |
| Safety Grounding | `annotate/subgraphs/safety.py` | Both profiler and verifier must support acceptance. Unavailable safeguards remain unresolved. |

The coordinator owns deterministic patch application, line mappings, validation
and persistence. Repair memory separates original evidence from candidate code
and projects relevant context to each role. An accepted repair is required for
accepted vulnerability annotations. Effective repair diffs can activate context
checking even if no textual source description is available. They never enter
the code-only checker's input.

`configs/annotate/pipeline.yaml` assigns models to the paper's annotation roles.
MiniMax M3 serves as Code Checker and Line Localizer. GPT-5.6 Terra serves as
Evidence Agent and Line Agent. Kimi K2.7 Code fills the remaining five roles.
The configuration templates require
separate explicit provider/model environment bindings, 24K output limits,
temperature 0.2 for MiniMax/Terra and provider-default temperature for Kimi.
Supply the provider settings through the environment variables in `configs/example.env`.

The reference index comprises the 842 allowed or reviewable entries in CWE 4.20.
CWE retrieval uses Qwen3-Embedding-0.6B and Qwen3-Reranker-4B, lexical/semantic
top-50, one-hop expansion from fused top-20, reranking up to 80 definitions and
top-20 validation. Missing root-cause evidence fails in the mainline template.
RQ4 compares retrieval with traversal. The template runs both non-vulnerability assessments before
combining their decisions (`independent_full`). The gated mode instead runs the second assessment conditionally.

Use `diagvul annotate --help` and `diagvul annotate check-config` before a canary. Freeze
dataset/config/provider/source identities. Paired durable checkpoints support
recovery only under unchanged contracts. Start a new run when the source or configuration changes.

```bash
diagvul annotate check-config --annotate-config CONFIG --dataset DATA --require-api-keys
diagvul annotate run-batch --annotate-config CONFIG --dataset DATA --run-id RUN_ID --limit N
```

Omitting `--limit` processes all matching samples. `export-dataset` exports a current run.
`build-final-datasets` combines multiple runs and independent profiler and verifier
decisions into nine partitions with fixed acceptance counts.

## Reviewed dataset revisions and export

`python -m diagvul.split.quality_patch --help` creates a new quality revision from
a checksum-bound exclusion ledger. It verifies parent identity, exact excluded
rows and retained fields. Untouched evaluation splits remain byte-identical.
It never installs over the old release or removes its parent.

`python -m diagvul.annotate.publication --help` builds the six-column DiagVul
package (`id`, `project`, `code`, `label`, `info_vul`, `info_nonvul`). The local
publication contract binds all three source manifests, reviewed
corrections, split counts, missing-project policy, local privacy markers and the
public README hash. Count expectations belong to that version's contract.
Annotation changes and source-ID mappings remain in a separate private audit
directory. The command validates a local package. It does not upload or publish.
Original source code and labels remain unchanged, and unresolved coordinates,
private markers, altered tokens or input drift stop export.

## Training and evaluation

See [modeling](modeling.md) for the supervision strategies and single-run evaluators.
New preparation can bind the revised dataset, while historical checkpoints retain
their actual original population. Missing model probabilities remain unobserved.

The paper evaluates binary detection on all functions and diagnosis on vulnerable
functions. [The fixed issue map](reference/README.md) identifies the reference
shared across models for every vulnerable Test and Test-Fresh function.
