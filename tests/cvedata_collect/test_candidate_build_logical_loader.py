from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import threading

from diagvul.collection.candidate_build.logical_loader import LogicalRollupReader


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def test_reads_reconciliation_record_from_exact_commit_not_worktree(
    tmp_path: Path,
) -> None:
    cve_id = "CVE-2026-12345"
    record_path = f"cves/2026/12xxx/{cve_id}.json"
    repo = tmp_path / "cvelistV5"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "candidate-test@example.invalid")
    _git(repo, "config", "user.name", "Candidate Test")
    path = repo / record_path
    path.parent.mkdir(parents=True)
    record = {
        "dataType": "CVE_RECORD",
        "cveMetadata": {
            "cveId": cve_id,
            "state": "PUBLISHED",
            "datePublished": "2026-03-04T05:06:07Z",
        },
        "containers": {
            "cna": {
                "descriptions": [{"lang": "en", "value": "Frozen description"}]
            }
        },
    }
    payload = json.dumps(record, sort_keys=True).encode("utf-8")
    path.write_bytes(payload)
    _git(repo, "add", record_path)
    _git(repo, "commit", "-m", "fixture")
    snapshot = _git(repo, "rev-parse", "HEAD")

    # A dirty worktree must not influence a frozen snapshot read.
    path.write_text("{}", encoding="utf-8")
    reader = object.__new__(LogicalRollupReader)
    reader.reconciliation_snapshot_sha = snapshot
    reader.reconciliation_repository = repo
    reader.selected_cves = {cve_id: "2026-03-04T05:06:07Z"}
    reader.reconciliation_paths = {cve_id: record_path}
    reader._reconciliation_cache = {}
    reader._reconciliation_lock = threading.Lock()

    reader._validate_reconciliation_commit()
    observed = reader.read_reconciliation_cve(cve_id)

    assert observed.record == record
    assert observed.sha256 == hashlib.sha256(payload).hexdigest()
    assert observed.size == len(payload)
    assert observed.descriptor() == {
        "reconciliation_snapshot_sha": snapshot,
        "reconciliation_record_path": record_path,
        "reconciliation_record_sha256": observed.sha256,
        "reconciliation_record_size": len(payload),
    }
    assert reader.read_reconciliation_cve(cve_id) is observed
