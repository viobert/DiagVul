from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from datasets import Dataset, load_from_disk

from diagvul.annotate.runs.merge import merge_annotation_runs
from diagvul.annotate.runs.run import export_annotation_run_dataset


def _input_row(sample_id: int, *, code: str | None = None) -> dict:
    return {
        "id": sample_id,
        "source_id": f"fake/source#{sample_id}",
        "split": "all",
        "project": "fake/project",
        "cwe_id": ["CWE-787"],
        "code": code or f"int sample_{sample_id}(void) {{ return 0; }}",
        "fixed_code": "",
        "lines": [1],
        "description": "fake",
        "label": True,
    }


def _result(sample_id: int, *, execution: str, decision: str | None) -> dict:
    return {
        "id": str(sample_id),
        "execution": execution,
        "decision": decision,
        "stop_node": "fake_agent",
        "workflow": [],
        "node_metrics": [
            {
                "step": 1,
                "agent": "fake_agent",
                "status": "ok" if execution == "completed" else "error",
                "model": "fake-model",
                "duration_ms": 10.0,
                "token_usage": {
                    "status": "available",
                    "model_calls": 1,
                    "usage_available_calls": 1,
                    "usage_missing_calls": 0,
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "total_tokens": 15,
                },
            }
        ],
        "substage_metrics": [],
    }


def _dataset_record(
    row: dict,
    *,
    execution: str,
    decision: str | None,
) -> dict:
    record = {
        key: row[key]
        for key in ("id", "source_id", "split", "project", "code", "fixed_code", "label")
    }
    accepted = execution == "completed" and decision == "accepted"
    record.update(
        {
            "info_vul": [
                {
                    "issue_id": "VULN-001",
                    "primary_lines": [1],
                    "supporting_lines": [],
                    "cwe_id": ["CWE-787"],
                    "cwe_evidence_summary": (
                        "The fake write matches the selected CWE."
                    ),
                    "cwe_rejected_alternatives": [],
                    "line_localization": [
                        {"line": 1, "role": "root_cause", "reason": "fake"}
                    ],
                    "reason_summary": "The fake operation is unsafe.",
                    "fix_reason_summary": "The replacement returns safely.",
                    "keywords": [
                        "fake unsafe operation",
                        "missing fake guard",
                        "fake security impact",
                    ],
                }
            ]
            if accepted
            else [],
            "info_nonvul": [],
        }
    )
    record["fixed_code"] = "int repaired(void) { return 0; }" if accepted else ""
    return record


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row))
            handle.write("\n")


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_run(
    *,
    run_dir: Path,
    rows: list[dict],
    outcomes: dict[str, tuple[str, str | None]],
    contract_fingerprint: str = "sha256:contract",
) -> None:
    dataset_path = run_dir.parent / f"{run_dir.name}_dataset"
    Dataset.from_list(rows).save_to_disk(str(dataset_path))
    manifest = [
        {
            "schema_version": "flow4.annotation_run_manifest_item.v1",
            "run_id": run_dir.name,
            "shard_id": 0,
            "row_index": index,
            "sample_id": str(row["id"]),
            "label": row["label"],
            "split": row["split"],
            "source_id": row["source_id"],
        }
        for index, row in enumerate(rows)
    ]
    results = []
    dataset_records = []
    errors = []
    for row in rows:
        sample_id = str(row["id"])
        execution, decision = outcomes[sample_id]
        results.append(_result(row["id"], execution=execution, decision=decision))
        dataset_records.append(
            _dataset_record(row, execution=execution, decision=decision)
        )
        if execution == "error":
            errors.append(
                {
                    "sample_id": sample_id,
                    "stop_node": "fake_agent",
                    "error_type": "FakeError",
                    "message": "failed",
                }
            )
    run_dir.mkdir(parents=True)
    (run_dir / "run_state.json").write_text(
        json.dumps(
            {
                "schema_version": "flow4.annotation_run_state.v2",
                "status": "completed",
                "ok": not errors,
                "run_id": run_dir.name,
                "run_dir": str(run_dir),
                "dataset": str(dataset_path),
                "workflow_mode": "full",
                "label_filter": "vul",
                "run_config": {
                    "git_sha": "fake",
                    "config_fingerprint": f"sha256:{run_dir.name}",
                    "annotation_contract_fingerprint": contract_fingerprint,
                    "cwe_artifact_fingerprint": "sha256:cwe",
                    "trace_output": None,
                },
                "manifest": manifest,
            }
        ),
        encoding="utf-8",
    )
    _write_jsonl(run_dir / "all_results.jsonl", results)
    _write_jsonl(run_dir / "dataset_records.jsonl", dataset_records)
    _write_csv(
        run_dir / "review.csv",
        ["sample_id", "label", "stop_node", "decision", "reason"],
        [],
    )
    _write_csv(
        run_dir / "errors.csv",
        ["sample_id", "stop_node", "error_type", "message"],
        errors,
    )


def _write_manual_table(path: Path, row: dict) -> None:
    code_lines = "\n".join(f"      {line}" for line in row["code"].splitlines())
    path.write_text(
        "samples:\n"
        f'  - sample_id: "{row["id"]}"\n'
        f'    source_id: "{row["source_id"]}"\n'
        "    label: true\n"
        "    code: |\n"
        f"{code_lines}\n"
        "    decision: exclude\n"
        '    decided_at: "2026-07-13"\n'
        "    note: test exclusion\n",
        encoding="utf-8",
    )


class AnnotateMergeTests(unittest.TestCase):
    def test_error_recovery_merge_and_export_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            rows = [_input_row(1), _input_row(2)]
            base = root / "base"
            overlay = root / "overlay"
            output = root / "merged"
            table = root / "low_quality.yaml"
            _write_run(
                run_dir=base,
                rows=rows,
                outcomes={"1": ("error", None), "2": ("completed", "accepted")},
            )
            _write_run(
                run_dir=overlay,
                rows=[rows[0]],
                outcomes={"1": ("completed", "accepted")},
            )
            _write_manual_table(table, rows[0])

            summary = merge_annotation_runs(
                base_run_dir=base,
                overlay_run_dirs=[overlay],
                output_run_dir=output,
                manual_quality_table=table,
            )

            self.assertTrue(summary["ok"])
            self.assertEqual(summary["selected_samples"], 2)
            self.assertEqual(summary["replaced_samples"], 1)
            self.assertEqual(summary["manual_quality_excluded_sample_ids"], ["1"])
            merge_manifest = [
                json.loads(line)
                for line in (output / "merge_manifest.jsonl").read_text().splitlines()
            ]
            self.assertEqual(merge_manifest[0]["selected_run_id"], "overlay")
            self.assertEqual(merge_manifest[1]["selected_run_id"], "base")
            self.assertTrue((output / "stats" / "outcome_overview.png").is_file())
            self.assertTrue((output / "error_summary.csv").is_file())

            export = export_annotation_run_dataset(
                run_dir=output,
                output_path=root / "exported",
            )
            exported = load_from_disk(str(root / "exported"))
            self.assertEqual(export["manual_quality_excluded_records"], 1)
            self.assertEqual(export["exported_records"], 1)
            self.assertEqual([str(value) for value in exported["id"]], ["2"])

    def test_overlay_cannot_target_non_error_base_sample(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            row = _input_row(1)
            _write_run(
                run_dir=root / "base",
                rows=[row],
                outcomes={"1": ("completed", "accepted")},
            )
            _write_run(
                run_dir=root / "overlay",
                rows=[row],
                outcomes={"1": ("completed", "accepted")},
            )
            with self.assertRaisesRegex(ValueError, "targets non-error base"):
                merge_annotation_runs(
                    base_run_dir=root / "base",
                    overlay_run_dirs=[root / "overlay"],
                    output_run_dir=root / "merged",
                    manual_quality_table=None,
                )

    def test_overlay_input_fingerprint_must_match(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            base_row = _input_row(1)
            overlay_row = _input_row(1, code="int changed(void) { return 1; }")
            _write_run(
                run_dir=root / "base",
                rows=[base_row],
                outcomes={"1": ("error", None)},
            )
            _write_run(
                run_dir=root / "overlay",
                rows=[overlay_row],
                outcomes={"1": ("completed", "accepted")},
            )
            with self.assertRaisesRegex(ValueError, "input fingerprint mismatch"):
                merge_annotation_runs(
                    base_run_dir=root / "base",
                    overlay_run_dirs=[root / "overlay"],
                    output_run_dir=root / "merged",
                    manual_quality_table=None,
                )

    def test_overlay_annotation_contract_must_match(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            row = _input_row(1)
            _write_run(
                run_dir=root / "base",
                rows=[row],
                outcomes={"1": ("error", None)},
                contract_fingerprint="sha256:old",
            )
            _write_run(
                run_dir=root / "overlay",
                rows=[row],
                outcomes={"1": ("completed", "accepted")},
                contract_fingerprint="sha256:new",
            )
            with self.assertRaisesRegex(ValueError, "contract fingerprint mismatch"):
                merge_annotation_runs(
                    base_run_dir=root / "base",
                    overlay_run_dirs=[root / "overlay"],
                    output_run_dir=root / "merged",
                    manual_quality_table=None,
                )

    def test_unrecovered_error_fails_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            row = _input_row(1)
            _write_run(
                run_dir=root / "base",
                rows=[row],
                outcomes={"1": ("error", None)},
            )
            _write_run(
                run_dir=root / "overlay",
                rows=[row],
                outcomes={"1": ("error", None)},
            )
            with self.assertRaisesRegex(ValueError, "left base errors unrecovered"):
                merge_annotation_runs(
                    base_run_dir=root / "base",
                    overlay_run_dirs=[root / "overlay"],
                    output_run_dir=root / "merged",
                    manual_quality_table=None,
                )


if __name__ == "__main__":
    unittest.main()
