# DiagVul 1.0.0

**What Counts as a Match in Vulnerability Detection? A Dataset with Fine-Grained Annotations Linking Root-Cause Lines to Weakness Types**

DiagVul contains 140,140 C/C++ functions. Each positive record links the evidence
for a vulnerability to its weakness type. Each negative record describes the
operations and safeguards that support its label.

## Partitions

| File | Vulnerable | Non-vulnerable | Functions | Distinct CWEs |
|---|---:|---:|---:|---:|
| train.parquet | 11,412 | 99,748 | 111,160 | 438 |
| validation.parquet | 1,314 | 12,458 | 13,772 | 295 |
| test.parquet | 1,263 | 12,443 | 13,706 | 280 |
| test-fresh.parquet | 159 | 1,343 | 1,502 | 68 |
| **Total** | **14,148** | **125,992** | **140,140** | **439** |

CWE counts use the union of assigned identifiers. The corpus spans 1,796
distinct non-null project labels. Test-Fresh contains functions from a separate
collection of disclosures from February through August 2026. Keep both test
partitions separate from training and validation. The independent PrimeVul and
unseen-CWE evaluations in the paper use external samples.

## Reading the data

Run `sha256sum -c SHA256SUMS` from the extracted directory. The inner manifest
covers all four Parquet files, the schema, this guide and dataset.json.
The adjacent dataset.json gives per-file counts, byte sizes and hashes.
The nested field types are defined in schema.json.

```python
import pyarrow.compute as pc
import pyarrow.parquet as pq

table = pq.read_table("train.parquet", columns=["id", "project", "label"])
print(table.num_rows, pc.sum(table["label"]).as_py())
```

Use **(partition, id)** as the key. Integer IDs restart at 1 in each file.
The `project` field is null in 154 records. `label` is a Boolean. The `code`
column contains source text. Line numbers start at 1 and refer to
`code.splitlines()`, counting blank lines. Reformatting a function can invalidate
its coordinates.

For vulnerable functions, `info_vul` contains one or more issues. Each issue
groups the primary and supporting lines, line roles, CWE assignments, causal
explanation and repair rationale. A single line can have multiple roles.
For non-vulnerable functions, `info_nonvul` documents operation and protection
lines, the risk surface and the safety rationale. The complementary list is
empty in each record. The release omits replacement source files, internal IDs,
run logs and review ledgers.

## Evaluation

The partitions correspond to Table 2 of the DiagVul paper. The repository
provides training sample lists in `docs/selection/` and the fixed evaluation
issue for each vulnerable test function in `docs/reference/issues.csv`.
The training importer maps null project names to empty strings in its local
copy and records the affected IDs. The four Parquet files keep the original
null values.

## Terms of use

Treat source text as research data. It includes insecure examples and may
contain credential-like strings. Upstream code and datasets retain their
respective terms. The Apache-2.0 license covers the DiagVul software.
The dataset has no assigned license. Redistribution review is pending.
