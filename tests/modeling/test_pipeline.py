from __future__ import annotations

import math
import unittest

from diagvul.modeling.infer.pipeline import (
    RequestAudit,
    RequestMemberAudit,
    SampleWorkItem,
    WorkerOutput,
    adapt_binary_result,
)


class RequestAuditTests(unittest.TestCase):
    def test_preserves_every_plan_member_and_legacy_final_fields(self):
        members = (
            RequestMemberAudit("positive", 2, "request-positive-2", "server-p", 200),
            RequestMemberAudit("negative", 1, "request-negative-1", "server-n", 200),
        )
        audit = RequestAudit(
            attempts=3,
            request_id="request-negative-1",
            response_header_request_id="server-n",
            data_parallel_rank=2,
            http_status=200,
            members=members,
        )

        self.assertEqual(audit.members, members)
        self.assertEqual(audit.request_id, "request-negative-1")

    def test_rejects_inconsistent_plan_summary(self):
        member = RequestMemberAudit("score", 2, "request-2", None, 200)
        with self.assertRaisesRegex(ValueError, "sum of member attempts"):
            RequestAudit(1, "request-2", None, 0, 200, (member,))
        with self.assertRaisesRegex(ValueError, "final member"):
            RequestAudit(2, "wrong-request", None, 0, 200, (member,))

    def test_failed_plan_preserves_only_its_completed_prefix(self):
        completed = RequestMemberAudit(
            "positive", 1, "request-positive-1", "server-p", 200
        )
        audit = RequestAudit(
            attempts=2,
            request_id="request-negative-1",
            response_header_request_id="server-n",
            data_parallel_rank=2,
            http_status=400,
            completed_members=(completed,),
        )

        self.assertEqual(audit.completed_members, (completed,))
        self.assertEqual(audit.members, ())
        with self.assertRaisesRegex(ValueError, "cannot contain"):
            RequestAudit(
                attempts=2,
                request_id="request-negative-1",
                response_header_request_id="server-n",
                data_parallel_rank=2,
                http_status=400,
                members=(completed,),
                completed_members=(completed,),
            )


class SampleWorkItemTests(unittest.TestCase):
    def test_copies_inputs_and_property_results(self):
        raw_sample = {"id": 7, "code": {"lines": ["a", "b"]}}
        messages = [{"role": "user", "content": {"parts": ["code"]}}]
        sample_context = {"line_count": 2, "limits": [1, 2]}

        item = SampleWorkItem(raw_sample, messages, sample_context)
        raw_sample["code"]["lines"].append("caller mutation")
        messages[0]["content"]["parts"].append("caller mutation")
        sample_context["limits"].append(3)

        obtained_sample = item.raw_sample
        obtained_messages = item.messages
        obtained_context = item.sample_context
        obtained_sample["code"]["lines"].append("property mutation")
        obtained_messages[0]["content"]["parts"].append("property mutation")
        obtained_context["limits"].append(4)

        self.assertEqual(item.raw_sample["code"]["lines"], ["a", "b"])
        self.assertEqual(item.messages[0]["content"]["parts"], ["code"])
        self.assertEqual(item.sample_context["limits"], [1, 2])

    def test_rejects_invalid_work_items(self):
        with self.assertRaisesRegex(ValueError, "raw_sample must not be empty"):
            SampleWorkItem({}, [{"role": "user", "content": "x"}], {})
        with self.assertRaisesRegex(ValueError, "messages must not be empty"):
            SampleWorkItem({"id": 1}, [], {})
        with self.assertRaisesRegex(ValueError, "must contain content"):
            SampleWorkItem({"id": 1}, [{"role": "user"}], {})
        with self.assertRaisesRegex(ValueError, "role must be"):
            SampleWorkItem({"id": 1}, [{"role": " user ", "content": "x"}], {})

    def test_rejects_non_json_and_non_finite_nested_values(self):
        with self.assertRaisesRegex(TypeError, "non-JSON value: tuple"):
            SampleWorkItem(
                {"id": 1, "bad": (1, 2)},
                [{"role": "user", "content": "x"}],
                {},
            )
        with self.assertRaisesRegex(ValueError, "non-finite"):
            SampleWorkItem(
                {"id": 1},
                [{"role": "user", "content": "x"}],
                {"score": math.inf},
            )


class WorkerOutputTests(unittest.TestCase):
    def test_all_three_outcome_branches(self):
        valid = WorkerOutput(
            {"status": "ok", "nested": [1]},
            "valid_prediction",
            True,
            {"label": 1, "score": 0.8},
            "vllm-test",
        )
        invalid = WorkerOutput(
            {"status": "invalid_prediction", "errors": ["bad json"]},
            "invalid_prediction",
            True,
            {"protocol_valid": False},
            "vllm-test",
        )
        infrastructure = WorkerOutput(
            {"status": "http_error", "message": "timeout"},
            "infrastructure_error",
            False,
            None,
            None,
        )

        self.assertTrue(valid.writable)
        self.assertEqual(valid.metric_record["score"], 0.8)
        self.assertTrue(invalid.writable)
        self.assertFalse(invalid.metric_record["protocol_valid"])
        self.assertFalse(infrastructure.writable)

    def test_copies_inputs_and_property_results(self):
        artifact = {"status": "ok", "nested": [1]}
        metric = {"values": [0.2]}
        model_io = {"selection": {"selection_position": 0}}
        output = WorkerOutput(
            artifact,
            "valid_prediction",
            True,
            metric,
            "vllm-test",
            model_io,
        )
        artifact["nested"].append(2)
        metric["values"].append(0.3)
        model_io["selection"]["selection_position"] = 1

        obtained_artifact = output.artifact_row
        obtained_metric = output.metric_record
        obtained_model_io = output.model_io_sample
        obtained_artifact["nested"].append(3)
        obtained_metric["values"].append(0.4)
        obtained_model_io["selection"]["selection_position"] = 2

        self.assertEqual(output.artifact_row["nested"], [1])
        self.assertEqual(output.metric_record["values"], [0.2])
        self.assertEqual(
            output.model_io_sample["selection"]["selection_position"],
            0,
        )

    def test_rejects_illegal_status_combinations(self):
        with self.assertRaisesRegex(ValueError, "unsupported worker outcome"):
            WorkerOutput({"status": "x"}, "other", True, None, None)
        with self.assertRaisesRegex(TypeError, "writable must be a boolean"):
            WorkerOutput({"status": "ok"}, "valid_prediction", 1, None, None)
        with self.assertRaisesRegex(ValueError, "requires writable=True"):
            WorkerOutput(
                {"status": "invalid_prediction"},
                "invalid_prediction",
                False,
                None,
                None,
            )
        with self.assertRaisesRegex(ValueError, "requires writable=False"):
            WorkerOutput(
                {"status": "http_error"},
                "infrastructure_error",
                True,
                None,
                None,
            )
        with self.assertRaisesRegex(ValueError, "infrastructure failures"):
            WorkerOutput(
                {"status": "http_error"},
                "infrastructure_error",
                False,
                {"score": 0.5},
                None,
            )
        with self.assertRaisesRegex(ValueError, "may not carry a model_io_sample"):
            WorkerOutput(
                {"status": "http_error"},
                "infrastructure_error",
                False,
                None,
                None,
                {"selection": {"selection_position": 0}},
            )

    def test_rejects_invalid_json_and_fingerprint(self):
        with self.assertRaisesRegex(TypeError, "non-JSON value: set"):
            WorkerOutput(
                {"status": "ok", "bad": {1}},
                "valid_prediction",
                True,
                None,
                None,
            )
        with self.assertRaisesRegex(ValueError, "non-empty stripped"):
            WorkerOutput({"status": "ok"}, "valid_prediction", True, None, " vllm ")


class BinaryAdapterTests(unittest.TestCase):
    def test_ok_is_valid_writable_and_metric_eligible(self):
        row = {
            "status": "ok",
            "system_fingerprint": "vllm-test",
            "label": 1,
            "probability_vulnerable": 0.8,
        }
        output = adapt_binary_result(row)
        row["probability_vulnerable"] = 0.1

        self.assertEqual(output.outcome_status, "valid_prediction")
        self.assertTrue(output.writable)
        self.assertEqual(output.artifact_row["probability_vulnerable"], 0.8)
        self.assertEqual(output.metric_record["probability_vulnerable"], 0.8)

    def test_non_ok_is_infrastructure_and_not_writable(self):
        output = adapt_binary_result(
            {
                "status": "timeout",
                "system_fingerprint": None,
                "message": "deadline exceeded",
            }
        )
        self.assertEqual(output.outcome_status, "infrastructure_error")
        self.assertFalse(output.writable)
        self.assertIsNone(output.metric_record)

    def test_adapter_does_not_reclassify_json_invalid_prediction(self):
        with self.assertRaisesRegex(
            ValueError, "not a binary infrastructure status"
        ):
            adapt_binary_result(
                {
                    "status": "invalid_prediction",
                    "system_fingerprint": "vllm-test",
                }
            )

        explicit = WorkerOutput(
            {"status": "invalid_prediction"},
            "invalid_prediction",
            True,
            None,
            "vllm-test",
        )
        self.assertEqual(explicit.outcome_status, "invalid_prediction")
        self.assertTrue(explicit.writable)

    def test_rejects_missing_or_invalid_status(self):
        with self.assertRaisesRegex(ValueError, "status must be"):
            adapt_binary_result({"system_fingerprint": None})
        with self.assertRaisesRegex(TypeError, "must be a string or None"):
            adapt_binary_result({"status": "ok", "system_fingerprint": ["bad"]})


if __name__ == "__main__":
    unittest.main()
