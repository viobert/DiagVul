from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, TextIO

from datasets import Dataset

from diagvul.common.io import load_hf_dataset, save_dataset, validate_sequential_id as _validate_sequential_id
from diagvul.common.schema import normalize_label

REQUIRED_CLEAN_COLUMNS = {"id", "source_id", "code", "label"}


def load_clean_input(dataset_path: Path) -> Dataset:
    if not Path(dataset_path).exists():
        raise FileNotFoundError(dataset_path)
    dataset = load_hf_dataset(dataset_path)
    missing = sorted(REQUIRED_CLEAN_COLUMNS - set(dataset.column_names))
    if missing:
        raise ValueError(f"Missing required columns for clean: {missing}")
    return dataset


def _source_name(source_id: str) -> str:
    if "/" not in source_id:
        raise ValueError(f"Invalid source_id without source prefix: {source_id!r}")
    return source_id.split("/", 1)[0]


def _label_name(value: Any) -> str:
    return "vul" if normalize_label(value) else "nonvul"


_label_key = _label_name


def _progress(stream: TextIO | None, label: str, idx: int, progress_every: int) -> None:
    if stream is not None and progress_every and idx and idx % progress_every == 0:
        print(f"{label}={idx}", file=stream, flush=True)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _write_jsonl(handle: TextIO, item: dict[str, Any]) -> None:
    handle.write(json.dumps(item, ensure_ascii=False))
    handle.write("\n")


def _load_dataset_from_records(records_path: Path, output_path: Path, summary_path: Path) -> Dataset:
    def records() -> Iterable[dict[str, Any]]:
        with records_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                yield json.loads(line)
    return save_dataset(records(), output_path, summary_path=summary_path, reindex=False)


def _counter_to_nested_dict(counter: Counter[tuple[str, str]]) -> dict[str, dict[str, int]]:
    output: dict[str, dict[str, int]] = defaultdict(lambda: {"vul": 0, "nonvul": 0})
    for (source, label), count in counter.items():
        output[source][label] = int(count)
    return {source: output[source] for source in sorted(output)}


def _increment(counter: Counter[tuple[str, str]], source: str, label: str, value: int = 1) -> None:
    counter[(source, label)] += value


def bad_code_reuse_contract(dataset_path: Path, output_path: Path) -> dict[str, str]:
    """Bind reusable bad-code filtering to exact artifacts and implementation."""
    def tree_hash(directory: Path) -> str:
        directory = Path(directory)
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        digest = hashlib.sha256()
        for path in sorted(directory.rglob("*")):
            if path.is_symlink():
                raise ValueError(f"Cannot fingerprint a dataset containing symlinks: {path}")
            if path.is_file():
                digest.update(path.relative_to(directory).as_posix().encode())
                digest.update(b"\0")
                with path.open("rb") as handle:
                    for block in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(block)
                digest.update(b"\0")
        return "sha256:" + digest.hexdigest()

    package = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for relative in ("clean/base.py", "clean/steps/bad_code.py", "clean/formatting.py",
                     "clean/lexical.py", "common/io.py", "common/schema.py"):
        digest.update(relative.encode())
        digest.update(b"\0")
        digest.update((package / relative).read_bytes())
        digest.update(b"\0")
    return {"schema": "diagvul.clean.bad_code_reuse.v1",
            "input": tree_hash(dataset_path), "output": tree_hash(output_path),
            "implementation": "sha256:" + digest.hexdigest()}
