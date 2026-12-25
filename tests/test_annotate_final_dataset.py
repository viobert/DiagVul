from __future__ import annotations

import unittest

from diagvul.annotate.final_dataset import classify_nonvul_group


class FinalAnnotationDatasetTest(unittest.TestCase):
    def test_nonvul_selection_groups_cover_four_outcomes(self) -> None:
        profiler_pass = {"decision": "non_vul", "risk_surface": "memory_bounds"}
        profiler_fail = {"decision": "non_vul", "risk_surface": "none"}
        verifier_pass = {"decision": "non_vul", "quality": "high"}
        verifier_fail = {"decision": "uncertain", "quality": "reject"}

        self.assertEqual(
            classify_nonvul_group(profiler_pass, verifier_pass),
            ("nonvul_both_passed", True, True),
        )
        self.assertEqual(
            classify_nonvul_group(profiler_pass, verifier_fail),
            ("nonvul_profiler_only", True, False),
        )
        self.assertEqual(
            classify_nonvul_group(profiler_fail, verifier_pass),
            ("nonvul_verifier_only", False, True),
        )
        self.assertEqual(
            classify_nonvul_group(profiler_fail, verifier_fail),
            ("nonvul_neither", False, False),
        )


if __name__ == "__main__":
    unittest.main()
