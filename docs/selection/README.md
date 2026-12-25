# DiagVul second-stage samples

Use [balanced-train-ids.txt](balanced-train-ids.txt) for the 22,824-example
reconstruction described in RQ2. Each line is one **Train** ID, starting from
the release's one-based `id` column. The lists follow the order of
`train.parquet`. Other splits reuse these numbers, so match on Train and ID
together. Every listed ID occurs once in its file.

| Selection | Vulnerable | Non-vulnerable | Total |
|---|---:|---:|---:|
| [Balanced reconstruction](balanced-train-ids.txt) | 11,412 | 11,412 | 22,824 |
| [Historical selection retained in Train](historical-retained-train-ids.txt) | 11,412 | 11,415 | 22,827 |
| Original Qwen3.5-9B selection | 11,415 | 11,415 | 22,830 |

## Which examples did the models see?

The Qwen3.5-9B experiments used 111,163 training examples. All three
two-stage comparisons shared the same 22,830 examples in stage two.
The two runs initialized from **Label only** used the same epoch-two
checkpoint, sample groups and order, learning-rate schedule and 510 updates.
One continued with binary labels and the other switched to **FG w/o Expl.**
DiagVul-FT started from **FG w/ Expl.** and switched to **FG w/o Expl.**

The release excludes three incomplete vulnerable functions from Train.
The second list maps every remaining member of the original selection to a
public ID. Llama-3.1-8B used the revised Train set of 111,160 examples and
these 22,827 retained examples in stage two. The revision preserved the
original non-vulnerable sample. The three excluded functions have no public ID.

[experiments.json](experiments.json) records the four comparisons, historical
checkpoint steps, shared settings and list checksums. The recorded steps
refer to the original runs. The ID files describe sample membership and
source order. Packing and loader order are separate from this order.

## How the balanced list was reconstructed

The reconstruction retains all 11,412 vulnerable functions in the revised
Train split. It allocates an equal number of non-vulnerable functions
proportionally across projects using Hamilton's largest-remainder method.
Rows without a project share a single group. Ties in the remainder are
resolved by project name in ascending order.

Within a project, selection ranks rows by the SHA-256 of the seed (42),
project, source identifier, original record identifier and zero-based
position in the frozen Train split, separated by NUL characters. The
reconstruction used the revised split before export. Removing three rows
changed subsequent row positions and therefore changed many ranks. The two
public lists share 13,049 functions, including all 11,412 vulnerable examples.

Use the supplied IDs to recover either selection. Applying the ranking
algorithm to newly assigned public identifiers draws a different sample.

## Apply the public IDs

The offline subset selector uses the public IDs with the following arguments.

```bash
python -m diagvul.training.stage2 --mode balanced --seed 42 \
  --balanced-train-ids docs/selection/balanced-train-ids.txt \
  --source-manifest /path/to/recipe/manifest.json \
  --source-manifest-sha256 RECIPE_SHA256 --output-dir /path/to/subset
```

Point `--source-manifest` at the complete Train recipe and pass its digest
with `--source-manifest-sha256`. Use a new directory for `--output-dir`.
The source must come from the public import, with missing project names
represented by empty strings. The selector checks the package identity,
ordered Train metadata, list digest and per-project quotas before copying
records. Validation reconstructs the ID list from the subset itself.

| Experiment key | First-stage recipe | Complete recipe for selection |
|---|---|---|
| `binary_to_binary_balanced` | `binary` | Same `binary` manifest |
| `binary_to_schema_balanced` | `binary` | `schema` |
| `rich_to_schema_balanced` | `rich` | `schema` |

Both second-stage recipes reference the same public IDs. The binary subset
also preserves the inference prompt from the complete binary recipe. Other
corpora use their own deterministic ranking when the ID option is omitted.

## Verify the lists

Run these commands from the source repository. The first verifies both
checksums, counts, ID ranges, order and overlap. The second also reads the
three metadata columns in the extracted Train file and verifies row identity,
label counts and the project quotas for each list.

```bash
python tools/check_selection.py
python tools/check_selection.py /path/to/DiagVul
```

Each list checksum covers decimal IDs in order, each followed by LF. The
Train metadata checksum covers successive UTF-8 JSON arrays
`[id,project,label]`, with no extra spaces, literal Unicode and a final LF
per row. Use the release's `SHA256SUMS` to check the full dataset files.
