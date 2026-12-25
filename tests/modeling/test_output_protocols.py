from __future__ import annotations

import json
import unittest

from diagvul.modeling.infer.protocols import (
    LOCALIZATION_JSON_PROTOCOL_ID,
    STRUCTURED_VULNERABILITY_MULTI_JSON_PROTOCOL_ID,
    STRUCTURED_VULNERABILITY_SINGLE_JSON_PROTOCOL_ID,
    LocalizationJsonProtocol,
    get_output_protocol,
    output_protocol_ids,
)


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


class OutputProtocolTests(unittest.TestCase):
    def setUp(self):
        self.protocol = LocalizationJsonProtocol()

    def test_registry_is_closed_and_unknown_protocols_fail_fast(self):
        self.assertEqual(
            set(output_protocol_ids()),
            {
                LOCALIZATION_JSON_PROTOCOL_ID,
                STRUCTURED_VULNERABILITY_MULTI_JSON_PROTOCOL_ID,
                STRUCTURED_VULNERABILITY_SINGLE_JSON_PROTOCOL_ID,
            },
        )
        self.assertIs(
            get_output_protocol(LOCALIZATION_JSON_PROTOCOL_ID),
            get_output_protocol(LOCALIZATION_JSON_PROTOCOL_ID),
        )
        with self.assertRaisesRegex(KeyError, "unknown output protocol"):
            get_output_protocol("diagvul.unknown.v1")
        with self.assertRaises(TypeError):
            get_output_protocol(1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            get_output_protocol(" diagvul.localization_json.v1")

    def test_capabilities_requirements_and_request_are_json_serializable(self):
        self.assertEqual(
            self.protocol.capabilities.to_dict(),
            {
                "hard_classification": True,
                "probability_scoring": False,
                "localization": True,
            },
        )
        self.assertEqual(
            self.protocol.server_requirements.to_dict(),
            {
                "structured_output_kind": "json_schema",
                "structured_outputs_backend": "xgrammar",
                "requires_logprobs": False,
                "requires_return_token_ids": False,
                "requires_tokenizer_eos_identity": False,
            },
        )
        request_fields = self.protocol.request_fields()
        json.dumps(request_fields, allow_nan=False)
        self.assertEqual(
            request_fields["structured_outputs"]["json"],
            self.protocol.json_schema(),
        )
        self.assertEqual(len(self.protocol.schema_sha256), 64)

    def test_schema_is_strict_at_every_object_level_and_encodes_states(self):
        schema = self.protocol.json_schema()
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(
            schema["required"], ["decision", "localization_status", "issues"]
        )
        issue = schema["properties"]["issues"]["items"]
        self.assertFalse(issue["additionalProperties"])
        self.assertEqual(issue["required"], ["line_roles"])
        line_role = issue["properties"]["line_roles"]["items"]
        self.assertFalse(line_role["additionalProperties"])
        self.assertEqual(line_role["required"], ["line", "role"])
        self.assertEqual(line_role["properties"]["line"]["minimum"], 1)
        self.assertEqual(len(schema["oneOf"]), 3)

        schema["title"] = "mutated by caller"
        self.assertNotEqual(self.protocol.json_schema()["title"], "mutated by caller")

    def test_valid_localized_output_is_canonicalized_without_changing_raw(self):
        payload = {
            "decision": "VULNERABLE",
            "localization_status": "LOCALIZED",
            "issues": [
                {
                    "line_roles": [
                        {"line": 9, "role": "sink"},
                        {"line": 3, "role": "root_cause"},
                    ]
                },
                {"line_roles": [{"line": 2, "role": "root_cause"}]},
            ],
        }
        raw = encoded(payload)
        outcome = self.protocol.parse(raw, line_count=10)
        self.assertTrue(outcome.valid)
        self.assertEqual(outcome.raw_text, raw)
        self.assertEqual(outcome.parsed_output, payload)
        self.assertEqual(
            outcome.canonical_output,
            {
                "decision": "VULNERABLE",
                "localization_status": "LOCALIZED",
                "issues": [
                    {"line_roles": [{"line": 2, "role": "root_cause"}]},
                    {
                        "line_roles": [
                            {"line": 3, "role": "root_cause"},
                            {"line": 9, "role": "sink"},
                        ]
                    },
                ],
            },
        )
        json.dumps(outcome.to_dict(), allow_nan=False)

    def test_other_two_legal_states_are_valid(self):
        for payload in (
            {
                "decision": "NON_VULNERABLE",
                "localization_status": "NOT_APPLICABLE",
                "issues": [],
            },
            {
                "decision": "VULNERABLE",
                "localization_status": "UNABLE_TO_LOCALIZE",
                "issues": [],
            },
        ):
            with self.subTest(payload=payload):
                outcome = self.protocol.parse(encoded(payload), line_count=4)
                self.assertTrue(outcome.valid)
                self.assertEqual(outcome.canonical_output, payload)

    def test_illegal_cross_field_combinations_are_invalid_predictions(self):
        invalid_payloads = (
            {
                "decision": "NON_VULNERABLE",
                "localization_status": "LOCALIZED",
                "issues": [{"line_roles": [{"line": 1, "role": "root_cause"}]}],
            },
            {
                "decision": "NON_VULNERABLE",
                "localization_status": "UNABLE_TO_LOCALIZE",
                "issues": [],
            },
            {
                "decision": "VULNERABLE",
                "localization_status": "NOT_APPLICABLE",
                "issues": [],
            },
            {
                "decision": "VULNERABLE",
                "localization_status": "LOCALIZED",
                "issues": [],
            },
            {
                "decision": "VULNERABLE",
                "localization_status": "UNABLE_TO_LOCALIZE",
                "issues": [{"line_roles": [{"line": 1, "role": "root_cause"}]}],
            },
        )
        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                outcome = self.protocol.parse(encoded(payload), line_count=3)
                self.assertFalse(outcome.valid)
                self.assertIn(
                    "invalid_combination",
                    {error.code for error in outcome.validation_errors},
                )
                json.dumps(outcome.to_dict(), allow_nan=False)

    def test_raw_output_must_be_exactly_one_json_object(self):
        valid = encoded(
            {
                "decision": "NON_VULNERABLE",
                "localization_status": "NOT_APPLICABLE",
                "issues": [],
            }
        )
        cases = {
            "markdown": f"```json\n{valid}\n```",
            "prose": f"Here is the result: {valid}",
            "trailing": f"{valid}\nextra",
            "array": "[]",
            "null": "null",
            "nan": '{"decision":NaN}',
            "empty": "",
        }
        for name, raw in cases.items():
            with self.subTest(name=name):
                outcome = self.protocol.parse(raw, line_count=1)
                self.assertFalse(outcome.valid)
                self.assertIsNone(outcome.canonical_output)

    def test_duplicate_json_keys_are_not_silently_overwritten(self):
        raw = (
            '{"decision":"VULNERABLE","decision":"NON_VULNERABLE",'
            '"localization_status":"NOT_APPLICABLE","issues":[]}'
        )
        outcome = self.protocol.parse(raw, line_count=1)
        self.assertFalse(outcome.valid)
        self.assertEqual(outcome.validation_errors[0].code, "duplicate_json_key")

    def test_validation_errors_identify_server_enforced_and_dynamic_rules(self):
        malformed = self.protocol.parse("not-json", line_count=2)
        self.assertEqual(
            [error.code for error in self.protocol.server_constraint_errors(malformed)],
            ["invalid_json"],
        )

        too_large = self.protocol.parse(
            encoded(
                {
                    "decision": "VULNERABLE",
                    "localization_status": "LOCALIZED",
                    "issues": [{"line_roles": [{"line": 3, "role": "root_cause"}]}],
                }
            ),
            line_count=2,
        )
        self.assertEqual(
            {error.code for error in too_large.validation_errors},
            {"line_out_of_range", "missing_root_cause"},
        )
        self.assertEqual(self.protocol.server_constraint_errors(too_large), ())

        below_minimum = self.protocol.parse(
            encoded(
                {
                    "decision": "VULNERABLE",
                    "localization_status": "LOCALIZED",
                    "issues": [{"line_roles": [{"line": 0, "role": "root_cause"}]}],
                }
            ),
            line_count=2,
        )
        self.assertIn(
            "line_below_minimum",
            {
                error.code
                for error in self.protocol.server_constraint_errors(below_minimum)
            },
        )

    def test_missing_and_additional_fields_are_rejected_at_every_level(self):
        payloads = (
            {
                "decision": "NON_VULNERABLE",
                "localization_status": "NOT_APPLICABLE",
                "issues": [],
                "reason": "extra",
            },
            {
                "decision": "VULNERABLE",
                "localization_status": "LOCALIZED",
                "issues": [{"line_roles": [], "summary": "extra"}],
            },
            {
                "decision": "VULNERABLE",
                "localization_status": "LOCALIZED",
                "issues": [
                    {
                        "line_roles": [
                            {"line": 1, "role": "root_cause", "reason": "extra"}
                        ]
                    }
                ],
            },
            {"decision": "NON_VULNERABLE", "issues": []},
        )
        for payload in payloads:
            with self.subTest(payload=payload):
                self.assertFalse(
                    self.protocol.parse(encoded(payload), line_count=2).valid
                )

    def test_dynamic_line_bounds_roles_and_per_issue_duplicates_are_strict(self):
        cases = {
            "zero": [{"line": 0, "role": "root_cause"}],
            "too_large": [{"line": 4, "role": "root_cause"}],
            "boolean": [{"line": True, "role": "root_cause"}],
            "float": [{"line": 1.0, "role": "root_cause"}],
            "bad_role": [{"line": 1, "role": "cause"}],
            "no_root": [{"line": 1, "role": "sink"}],
            "same_line_two_roles": [
                {"line": 1, "role": "root_cause"},
                {"line": 1, "role": "sink"},
            ],
        }
        for name, roles in cases.items():
            payload = {
                "decision": "VULNERABLE",
                "localization_status": "LOCALIZED",
                "issues": [{"line_roles": roles}],
            }
            with self.subTest(name=name):
                outcome = self.protocol.parse(encoded(payload), line_count=3)
                self.assertFalse(outcome.valid)
                self.assertGreater(len(outcome.validation_errors), 0)

    def test_lines_may_be_shared_across_distinct_issues(self):
        payload = {
            "decision": "VULNERABLE",
            "localization_status": "LOCALIZED",
            "issues": [
                {
                    "line_roles": [
                        {"line": 1, "role": "root_cause"},
                        {"line": 2, "role": "sink"},
                    ]
                },
                {
                    "line_roles": [
                        {"line": 1, "role": "root_cause"},
                        {"line": 3, "role": "sink"},
                    ]
                },
            ],
        }
        self.assertTrue(self.protocol.parse(encoded(payload), line_count=3).valid)

    def test_identical_issues_are_rejected(self):
        issue = {"line_roles": [{"line": 1, "role": "root_cause"}]}
        payload = {
            "decision": "VULNERABLE",
            "localization_status": "LOCALIZED",
            "issues": [issue, issue],
        }
        outcome = self.protocol.parse(encoded(payload), line_count=2)
        self.assertFalse(outcome.valid)
        self.assertIn(
            "duplicate_issue", {error.code for error in outcome.validation_errors}
        )

    def test_programmer_and_sample_context_errors_fail_fast(self):
        valid = encoded(
            {
                "decision": "NON_VULNERABLE",
                "localization_status": "NOT_APPLICABLE",
                "issues": [],
            }
        )
        with self.assertRaises(TypeError):
            self.protocol.parse(None, line_count=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.protocol.parse(valid, line_count=True)
        with self.assertRaises(TypeError):
            self.protocol.parse(valid, line_count=1.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.protocol.parse(valid, line_count=0)


if __name__ == "__main__":
    unittest.main()
