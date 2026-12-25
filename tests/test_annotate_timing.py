"""Runtime statistics retain missing-usage and historical merge semantics."""
import pytest

from diagvul.annotate.runs.merge import _cwe_timing_rows, _timing_rows
from diagvul.annotate.runs.tables import cwe_timing_csv_rows, timing_csv_rows


def test_merge_timing_preserves_nullable_usage_retries_and_order():
    records = [{"node_metrics": [
        {"agent": "z", "model": "m", "duration_ms": 1.23456},
        {"agent": "a", "model": "m", "duration_ms": 0.0004,
         "token_usage": {"model_calls": 1, "usage_available_calls": 1,
                         "input_tokens": 0, "total_tokens": 0},
         "transport_metrics": {"physical_attempts": 2, "transport_retries": 1,
                               "failed_attempts": 1, "retry_wait_ms": 0.125}},
        {"agent": "a", "model": "m", "duration_ms": 0.0005,
         "token_usage": {"model_calls": 1, "usage_missing_calls": 1}},
    ]}]
    rows = _timing_rows(records)
    assert [row["agent"] for row in rows] == ["a", "z"]
    assert rows[0] == {
        "agent": "a", "model": "m", "calls": 2, "total_ms": 0.001,
        "avg_ms": 0.001, "model_calls": 2, "physical_attempts": 2,
        "transport_retries": 1, "transport_failed_attempts": 1,
        "transport_retry_wait_ms": 0.125, "usage_status": "partial",
        "usage_available_calls": 1, "usage_missing_calls": 1,
        "input_tokens": 0, "output_tokens": None, "total_tokens": 0,
        "avg_total_tokens": 0.0,
    }
    assert rows[1]["usage_status"] == "unavailable"
    assert rows[1]["total_tokens"] is None
    # Shard tables consume already aggregated rows without treating None as 0.
    assert timing_csv_rows([{"timing": rows}]) == rows


def test_cwe_statistics_preserve_each_entrypoints_stage_contract():
    records = [{"id": "1", "substage_metrics": [
        {"agent": "cwe_candidate_validator", "stage": " rerank ",
         "duration_ms": 2, "status": "error", "queue_wait_ms": 0.5,
         "provider_ms": 1.5, "request_count": 1,
         "token_usage": {"model_calls": 1, "usage_available_calls": 1,
                         "input_tokens": 0, "output_tokens": 2, "total_tokens": 2}},
    ]}]
    current = cwe_timing_csv_rows(records)
    historical = _cwe_timing_rows(records)
    assert current == [{
        "stage": "rerank", "calls": 1, "error_count": 1,
        "total_ms": 2.0, "avg_ms": 2.0, "p50_ms": 2.0, "p95_ms": 2.0,
        "max_ms": 2.0, "avg_queue_wait_ms": 0.5, "avg_provider_ms": 1.5,
        "request_count": 1, "model_calls": 1, "usage_status": "available",
        "input_tokens": 0, "output_tokens": 2, "total_tokens": 2,
    }]
    assert historical == [{**current[0], "stage": " rerank "}]
    records[0]["substage_metrics"][0]["stage"] = ""
    for aggregate in (cwe_timing_csv_rows, _cwe_timing_rows):
        with pytest.raises(ValueError, match="missing stage"):
            aggregate(records)
