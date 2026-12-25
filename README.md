# DiagVul

**What Counts as a Match in Vulnerability Detection? A Dataset with Fine-Grained Annotations Linking Root-Cause Lines to Weakness Types**

DiagVul is a benchmark for vulnerability detection and diagnosis in C/C++.
It pairs each annotated vulnerability with its root-cause lines and CWE type.
For non-vulnerable functions, it identifies the operations at risk and the
safeguards that protect them.

[Dataset](docs/dataset.md) · [Annotation](docs/workflows.md) · [Training](docs/selection/README.md) · [Evaluation](docs/modeling.md) · [Citation](CITATION.cff)

## Dataset

DiagVul contains **140,140 functions** from 1,796 projects. The 14,148 vulnerable
functions span 439 CWEs. Test-Fresh provides a separate evaluation on newly
disclosed vulnerabilities.

| Partition | Vulnerable | Non-vulnerable | Functions | Distinct CWEs |
|---|---:|---:|---:|---:|
| Train | 11,412 | 99,748 | 111,160 | 438 |
| Validation | 1,314 | 12,458 | 13,772 | 295 |
| Test | 1,263 | 12,443 | 13,706 | 280 |
| Test-Fresh | 159 | 1,343 | 1,502 | 68 |
| **Total** | **14,148** | **125,992** | **140,140** | **439** |

### Download and read the data

Download `DiagVul.zip` and `SHA256SUMS` from [Releases](https://github.com/viobert/DiagVul/releases). Save both files in an `assets` directory next to your checkout.
Run the following commands from the repository root.

```bash
(cd ../assets && sha256sum -c SHA256SUMS && unzip -n DiagVul.zip)
python -m pip install pyarrow
```

Each Parquet file contains one row per function. This example reads the
first annotated vulnerability in Test and prints its CWE and root-cause lines.

```python
import pyarrow.parquet as pq

test = pq.read_table("../assets/DiagVul/test.parquet",
                     columns=["id", "info_vul"], filters=[("label", "=", True)])
sample = test.slice(0, 1).to_pylist()[0]
issue = sample["info_vul"][0]
roots = [item["line"] for item in issue["line_localization"]
         if item["role"] == "root_cause"]
print(sample["id"], issue["cwe_id"], roots)
```

Use `(split, id)` to identify a function. Line numbers start at 1 and include
blank lines. A function can contain several issues. The [dataset guide](docs/dataset.md)
describes all six fields, and the [reference map](docs/reference/README.md)
specifies which issue to use for evaluation.

## Run the benchmark

Use Python 3.11 on Linux. Install the project and verify the extracted data
against the partition statistics in Table 2 and the training sample lists.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.12.1'
python -m pip install -c constraints/cpu-tested.txt -e '.[dev]'
python tools/verify_dataset.py ../assets/DiagVul
python tools/check_selection.py ../assets/DiagVul
```

Prepare the training data and fixed evaluation references in two new directories.
The importer preserves the original Parquet files. The reference builder checks
all 1,263 vulnerable functions in Test and 159 in Test-Fresh.

```bash
diagvul prepare-training import-public --package ../assets/DiagVul \
  --checksums-sha256 "$(cut -d' ' -f1 docs/dataset.sha256)" \
  --missing-project empty-string --output-root ../imported
python tools/prepare_references.py --dataset ../imported/dataset --output ../references
```

| Task | Command | Guide |
|---|---|---|
| Prepare and split data | `diagvul data` | [Data processing](docs/workflows.md) |
| Collect and annotate functions | `diagvul collect`, `diagvul annotate` | [Configuration](configs/annotate) and [prompts](prompts/annotate) |
| Prepare supervision and train models | `diagvul prepare-training`, `diagvul train` | [Sample selection and settings](docs/selection/README.md) |
| Run inference | `diagvul infer`, `diagvul model` | [Model configuration](docs/modeling.md) |
| Score detection and diagnosis | `diagvul evaluate-binary`, `diagvul evaluate-structured-fixed` | [Metrics](docs/modeling.md#single-run-diagnosis-metrics) |

Each command accepts `--help`. Model runs require local weights or provider
credentials. Copy [the environment template](configs/example.env) to `env/.env`
and fill in the settings for your workflow. To rebuild the dataset from source,
obtain the upstream datasets and install Git and clang-format.

The setup above uses CPU PyTorch for offline testing. Run the tests with
`python -m pytest`. For GPU experiments, follow the [model setup](docs/modeling.md).

## Citation and licensing

Please cite the [accompanying paper](CITATION.cff) when using DiagVul.
The DiagVul software is licensed under [Apache-2.0](LICENSE).
See [NOTICE](NOTICE) for third-party software and the [dataset guide](docs/dataset.md#terms-of-use)
for data usage terms.
