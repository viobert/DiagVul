from __future__ import annotations

import unittest

from diagvul.annotate.inputs.quality import definite_code_input_defect


class AnnotateInputQualityTests(unittest.TestCase):
    def test_accepts_complete_code_and_project_macros(self) -> None:
        self.assertIsNone(
            definite_code_input_defect(
                "SPL_METHOD(SplFileInfo, getFilename) { return; }"
            )
        )

    def test_rejects_terminal_fragment_after_comments(self) -> None:
        reason = definite_code_input_defect(
            'int length;\n"Length:%9u", // missing enclosing call\n'
        )

        self.assertIsNotNone(reason)
        self.assertIn("terminal token ','", str(reason))

    def test_rejects_unterminated_literal(self) -> None:
        reason = definite_code_input_defect('const char *value = "unfinished')

        self.assertEqual(reason, "The code ends inside an unterminated string literal.")


if __name__ == "__main__":
    unittest.main()
