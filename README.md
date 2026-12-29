# DiagVul

**What Counts as a Match in Vulnerability Detection? A Dataset with Fine-Grained Annotations Linking Root-Cause Lines to Weakness Types**

[Dataset](https://github.com/viobert/DiagVul/releases/latest) · [Annotation agents](agent/) · [Training](training/) · [Citation](CITATION.cff)

## Dataset

Download `DiagVul.zip` and extract the four Parquet partitions. Each row contains a C/C++ function, its label and the corresponding annotations. Use the partition and `id` together to identify a function.

```python
import pyarrow.parquet as pq

test = pq.read_table("DiagVul/test.parquet")
print(test.slice(0, 1).to_pylist()[0])
```

## Annotation

Use Python 3.11. The [agent workflow](agent/graph.py) links root-cause lines to CWE types and identifies safeguards in non-vulnerable functions. Set the environment variables in [models.yaml](agent/configs/models.yaml) and start the configured embedding and reranking services.

```bash
python -m pip install -r agent/requirements.txt
python -m agent index cwe_v4.20.xml
python -m agent annotate samples.jsonl annotations.jsonl
```

Each input record contains `id`, `code` and a Boolean `label`. Optional evidence fields are `description`, `fixed_code`, `lines` and `cwe_id`. The [prompts](agent/prompts/) and [role assignments](agent/configs/pipeline.yaml) define the annotation steps.

## Training

[train.py](training/train.py) runs two-stage LoRA fine-tuning with the [Qwen3.5-9B configuration](training/qwen35.yaml). It uses a customized LLaMA-Factory and Megatron Bridge backend with pre-partitioned packs and weights-only adapter initialization.

## License

Copyright 2026 DiagVul contributors. The [Apache 2.0 license](LICENSE) covers the software. Upstream terms apply to the dataset.
