# Fixed evaluation references

[issues.csv](issues.csv) identifies one reference issue for every vulnerable
function in Test (1,263) and Test-Fresh (159). The columns are the public
partition, its one-based function ID and an issue ID from that function's
`info_vul` list. IDs restart in each partition. Use both `split` and `id`
when looking up an issue.

The map preserves the study's reference choices. Forty Test functions use an
issue other than the first. Every Test-Fresh function uses its first issue.
The files generated below use the published line numbers and roles. These
differ from the original evaluation records for two Test functions, including
one change to a root-cause line set. Test-Fresh line and role sets agree
throughout.

## Prepare local inputs

Use the `dataset` directory produced by `diagvul prepare-training import-public`.
Keep the import receipt and source lock in its parent directory. Choose a new
output directory outside the checkout and import tree. From the repository
root, run

```sh
python tools/prepare_references.py --dataset ../imported/dataset --output ../references
```

The tool checks the [release digest](../dataset.sha256), the import's file hashes,
the public issue map and the content of the vulnerable rows. It verifies both
partitions with the fixed-reference loader before installing the output.

For each partition, the tool writes a cohort, a ledger, ground truth and a JSON object
with their file names and SHA-256 hashes. Use the contents of
`test.fixed_references.json` or `test-fresh.fixed_references.json` as the
`fixed_references` field in the corresponding evaluation configuration.
File names resolve relative to the configuration directory. Keep the
configuration alongside the files or adjust the two paths to match its
location. The zero-based `dataset_index` refers to the full partition,
including negative rows.

Use `test.cohort.json` or `test-fresh.cohort.json` with cohort name `main`.
Each file binds the full partition fingerprint and the ordered indices of all
vulnerable examples. Use `sha256sum` to obtain the cohort file digest.

The generated ground truth contains source text and annotations. Keep these
files local. Only the mapping of public identifiers belongs in the repository.
