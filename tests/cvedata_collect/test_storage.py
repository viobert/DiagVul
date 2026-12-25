from __future__ import annotations

from pathlib import Path

import pytest

from diagvul.collection.storage import (
    RunLayout,
    RunStorage,
    atomic_write_json,
    atomic_write_jsonl,
    read_json_object,
    read_jsonl,
)


def test_atomic_jsonl_failure_preserves_previous_file(tmp_path: Path) -> None:
    output = tmp_path / "rows.jsonl"
    atomic_write_jsonl(output, [{"version": 1}])

    def broken_rows():
        yield {"version": 2}
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        atomic_write_jsonl(output, broken_rows())
    assert read_jsonl(output) == [{"version": 1}]
    assert not list(tmp_path.glob(".rows.jsonl.*.tmp"))


def test_run_lock_refuses_a_concurrent_owner(tmp_path: Path) -> None:
    storage = RunStorage(RunLayout(tmp_path.resolve(), "locked-run"))
    with storage.acquire_lock():
        with pytest.raises(FileExistsError, match="Run is locked"):
            with storage.acquire_lock():
                pass


def test_json_readers_fail_on_wrong_shape(tmp_path: Path) -> None:
    object_path = tmp_path / "object.json"
    atomic_write_json(object_path, [1, 2])
    with pytest.raises(ValueError, match="Expected a JSON object"):
        read_json_object(object_path)

    jsonl_path = tmp_path / "bad.jsonl"
    jsonl_path.write_text('{"ok":true}\n\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Blank JSONL row"):
        read_jsonl(jsonl_path)
