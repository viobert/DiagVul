"""Single-replicate scoring uses only synthetic IDs, labels and numeric scores."""
import hashlib
import json

import numpy as np
import pytest

from diagvul.inference.config import FIXED_REFERENCE_PROFILE
from diagvul.inference.fixed_reference import MODE
from diagvul.modeling.eval.binary_metrics import BinaryPredictions, paired_diagnosis


def inputs(root, mutation=None):
    # Two positives, 20 negatives. The second positive ties the highest negative.
    scores = np.array([4., 2., 2., *([0.] * 19)])
    data = BinaryPredictions(tuple(range(1, 23)), np.array([1, 1, *([0] * 20)]),
                             1 / (1 + np.exp(-scores)), scores, tuple(range(22)))
    meta = {"dataset": {"split": "test", "fingerprint": "example"},
            "model": {"served_model_name": "fixture", "manifest_sha256": "a" * 64}}
    rows = [{"id": i, "dataset_index": i - 1, "diagnosis_rate": 1, "eligible_for_scoring": True,
             "cwe_exact_at_1": 1, "matching": {"status": "matched"}, "scoring_mode": MODE}
            for i in [2, 1]]
    if mutation:
        mutation(rows)
    audit = b"".join((json.dumps(row) + "\n").encode() for row in rows)
    sha = hashlib.sha256(audit).hexdigest()
    report = {"dataset": dict(meta["dataset"], rows=22), "profile": {"mode": MODE},
              "model": {"model_id": "fixture", "model_manifest_sha256": "a" * 64},
              "sample_count": len(rows), "sample_audit": {"sha256": sha}}
    metrics = json.dumps(report).encode()
    (root / "sample_scores.jsonl").write_bytes(audit)
    (root / "metrics.json").write_bytes(metrics)
    (root / "manifest.json").write_text(json.dumps({
        "status": "complete", "profile": FIXED_REFERENCE_PROFILE,
        "files": {"metrics.json": hashlib.sha256(metrics).hexdigest(), "sample_scores.jsonl": sha}}))
    return data, meta, root


def test_same_cutoff_and_positive_denominator(tmp_path):
    args = inputs(tmp_path)
    result = paired_diagnosis(*args)
    assert result["diagnosis_rate"] == 1
    assert result["at_1_percent"] == dict(threshold=4, fpr=0, tpr=0.5, diagnosis_rate=0.5)
    assert result["at_5_percent"] == dict(threshold=2, fpr=0.05, tpr=1, diagnosis_rate=1)
    args[1]["model"]["served_model_name"] = "other"
    with pytest.raises(ValueError, match="same model"):
        paired_diagnosis(*args)


@pytest.mark.parametrize("mutation", [lambda rows: rows.pop(), lambda rows: rows.append(rows[0]),
                                      lambda rows: rows[0].update(dataset_index=7),
                                      lambda rows: rows[0].update(eligible_for_scoring=False)])
def test_inconsistent_paired_input_is_rejected(tmp_path, mutation):
    with pytest.raises(ValueError):
        paired_diagnosis(*inputs(tmp_path, mutation))


def test_rejects_score_drift(tmp_path):
    args = inputs(tmp_path)
    (tmp_path / "sample_scores.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="checksum"):
        paired_diagnosis(*args)
