from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from datasets import load_from_disk

from diagvul.common.io import _install_no_replace, save_dataset
from diagvul.common.resources import resource_path
from diagvul.common.schema import build_record, normalize_label, normalize_lines


def sample() -> dict:
    return build_record(source_id="fixture/function", split="all", project="fixture",
                        cwe_id=[], code="int f(void) { return 0; }", label=False)


class InputContractTests(unittest.TestCase):
    def test_labels_do_not_use_python_truthiness(self) -> None:
        for value, expected in [(True, True), (False, False), (0, False), (1, True)]:
            self.assertIs(normalize_label(value), expected)
        for value in ["false", "true", "0", "1", "", None, [], 2, -1, 0.0]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_label(value)

    def test_lines_preserve_valid_integral_values_and_reject_corruption(self) -> None:
        self.assertEqual(normalize_lines("1; 2.0, 1, 9007199254740993"),
                         [1, 2, 9007199254740993])
        for empty in [None, "", [], ()]:
            self.assertEqual(normalize_lines(empty), [])
        for value in ["1,bad,3", "2.5", "NaN", "inf", "0", "-1", "1,,2", [None], [True]]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_lines(value)


class DatasetPublicationTests(unittest.TestCase):
    def test_round_trip_does_not_mutate_input_records(self) -> None:
        row = sample()
        original = dict(row)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "dataset"
            result = save_dataset([row], output)
            self.assertEqual(result[0]["id"], 0)
            self.assertEqual(load_from_disk(str(output))[0], result[0])
            self.assertTrue((output.parent / "hf_dataset_summary.json").is_file())
        self.assertEqual(row, original)

    def test_existing_output_is_rejected_before_consuming_input(self) -> None:
        def forbidden_input():
            self.fail("Existing outputs must be checked before input processing")
            yield sample()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "dataset"
            output.mkdir()
            marker = output / "keep"
            marker.write_text("original")
            with self.assertRaises(FileExistsError):
                save_dataset(forbidden_input(), output)
            self.assertEqual(marker.read_text(), "original")

    def test_failed_input_does_not_publish_dataset_or_summary(self) -> None:
        def broken_input():
            yield sample()
            raise ValueError("broken source")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "dataset"
            with self.assertRaisesRegex(ValueError, "broken source"):
                save_dataset(broken_input(), output)
            self.assertEqual(list(output.parent.iterdir()), [])

    def test_concurrent_empty_target_is_never_replaced(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, target = root / "source", root / "target"
            source.mkdir()
            (source / "data").write_text("staged")
            target.mkdir()
            with self.assertRaises(FileExistsError):
                _install_no_replace(source, target)
            self.assertTrue((source / "data").is_file())
            self.assertEqual(list(target.iterdir()), [])


class PackageResourceTests(unittest.TestCase):
    def test_prompts_and_fingerprint_are_independent_of_working_directory(self) -> None:
        from diagvul.annotate.llm.prompts import load_prompt
        from diagvul.annotate.runs.manifest import annotation_contract_fingerprint
        original = annotation_contract_fingerprint()
        with tempfile.TemporaryDirectory() as directory:
            with patch("pathlib.Path.cwd", return_value=Path(directory)):
                self.assertTrue(load_prompt("annotation_system_prompt.md"))
                self.assertEqual(annotation_contract_fingerprint(), original)
                self.assertTrue(resource_path("configs/datasets/datasets.yaml").is_file())

    def test_resource_paths_are_canonical_under_symlinked_checkouts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            physical = root / "physical"
            resource = physical / "resources/configs/modeling/example.toml"
            resource.parent.mkdir(parents=True)
            resource.write_text("fixture = true")
            logical = root / "logical"
            logical.symlink_to(physical, target_is_directory=True)
            with patch("diagvul.common.resources.files", return_value=logical):
                resolved = resource_path("configs/modeling/example.toml")
                self.assertEqual(resolved, resource)
                self.assertTrue(resolved.is_relative_to(resource_path("configs/modeling")))

    def test_resource_symlinks_cannot_escape_the_package(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "package"
            (package / "resources").mkdir(parents=True)
            outside = root / "outside.txt"
            outside.write_text("private fixture")
            (package / "resources/escape").symlink_to(outside)
            with patch("diagvul.common.resources.files", return_value=package):
                with self.assertRaisesRegex(ValueError, "escapes"):
                    resource_path("escape")

    def test_resource_traversal_is_rejected(self) -> None:
        for value in ["", "/etc/passwd", "../pyproject.toml", "prompts/../../x"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                resource_path(value)


if __name__ == "__main__":
    unittest.main()
