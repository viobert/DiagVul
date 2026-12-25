from __future__ import annotations

from types import SimpleNamespace
import unittest

from diagvul.annotate.llm.token_usage import (
    TokenUsageRecorder,
    normalize_token_usage,
    token_usage_from_agent_payload,
)


class AnnotateTokenUsageTests(unittest.TestCase):
    def test_normalizes_provider_and_langchain_field_names(self) -> None:
        self.assertEqual(
            normalize_token_usage(
                {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}
            ),
            {"input_tokens": 10, "output_tokens": 4, "total_tokens": 14},
        )
        self.assertEqual(
            normalize_token_usage({"input_tokens": 8, "output_tokens": 3}),
            {"input_tokens": 8, "output_tokens": 3, "total_tokens": 11},
        )

    def test_rejects_malformed_usage_instead_of_writing_zero(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be numeric"):
            normalize_token_usage({"prompt_tokens": "unknown"})

    def test_sums_direct_structured_attempts(self) -> None:
        usage = token_usage_from_agent_payload(
            {
                "raw_provider_responses": [
                    {
                        "usage": {
                            "prompt_tokens": 10,
                            "completion_tokens": 5,
                            "total_tokens": 15,
                        }
                    },
                    {
                        "usage": {
                            "prompt_tokens": 12,
                            "completion_tokens": 4,
                            "total_tokens": 16,
                        }
                    },
                ]
            }
        )
        self.assertEqual(usage["model_calls"], 2)
        self.assertEqual(usage["total_tokens"], 31)
        self.assertEqual(usage["status"], "available")

    def test_counts_unanswered_direct_request_as_missing_usage(self) -> None:
        usage = token_usage_from_agent_payload(
            {
                "raw_provider_requests": [{"model": "fake"}, {"model": "fake"}],
                "raw_provider_responses": [
                    {
                        "usage": {
                            "prompt_tokens": 10,
                            "completion_tokens": 5,
                            "total_tokens": 15,
                        }
                    }
                ],
            }
        )

        self.assertEqual(usage["status"], "partial")
        self.assertEqual(usage["model_calls"], 2)
        self.assertEqual(usage["usage_available_calls"], 1)
        self.assertEqual(usage["usage_missing_calls"], 1)
        self.assertEqual(usage["total_tokens"], 15)

    def test_callback_marks_missing_provider_usage_as_partial(self) -> None:
        recorder = TokenUsageRecorder()
        recorder.on_chat_model_start({}, [[]])
        recorder.on_llm_end(
            SimpleNamespace(
                llm_output={
                    "token_usage": {
                        "prompt_tokens": 7,
                        "completion_tokens": 2,
                        "total_tokens": 9,
                    }
                },
                generations=[],
            )
        )
        recorder.on_chat_model_start({}, [[]])
        recorder.on_llm_end(SimpleNamespace(llm_output={}, generations=[]))

        self.assertEqual(
            recorder.summary(),
            {
                "status": "partial",
                "model_calls": 2,
                "usage_available_calls": 1,
                "usage_missing_calls": 1,
                "input_tokens": 7,
                "output_tokens": 2,
                "total_tokens": 9,
            },
        )


if __name__ == "__main__":
    unittest.main()
