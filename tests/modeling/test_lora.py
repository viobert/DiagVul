from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from diagvul.modeling.infer import lora


class LoraValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.adapter_dir = self.root / "adapter"
        self.adapter_dir.mkdir()
        self.targets = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_a",
            "in_proj_b",
            "out_proj",
        ]
        config = {
            "base_model_name_or_path": "Qwen3.5-9B-text-v1",
            "inference_mode": True,
            "peft_type": "LORA",
            "r": 16,
            "rank_pattern": {},
            "target_modules": self.targets,
            "task_type": "CAUSAL_LM",
        }
        (self.adapter_dir / "adapter_config.json").write_text(
            json.dumps(config), encoding="utf-8"
        )
        (self.adapter_dir / "adapter_model.safetensors").write_bytes(
            b"unit-test-placeholder"
        )
        self.base_index = self.root / "model.safetensors.index.json"
        self.tensors: dict[str, lora.TensorMetadata] = {}
        weight_map: dict[str, str] = {}
        modules: list[str] = []
        for index in range(32):
            modules.extend(
                f"model.layers.{index}.mlp.{target}"
                for target in ("gate_proj", "up_proj", "down_proj")
            )
        for index in range(8):
            modules.extend(
                f"model.layers.{index}.self_attn.{target}"
                for target in ("q_proj", "k_proj", "v_proj", "o_proj")
            )
        for index in range(8, 32):
            modules.extend(
                f"model.layers.{index}.linear_attn.{target}"
                for target in (
                    "in_proj_qkv",
                    "in_proj_z",
                    "in_proj_a",
                    "in_proj_b",
                    "out_proj",
                )
            )
        self.assertEqual(len(modules), 248)
        for module in modules:
            prefix = f"base_model.model.{module}"
            self.tensors[f"{prefix}.lora_A.weight"] = lora.TensorMetadata(
                "bfloat16", (16, 32), True
            )
            self.tensors[f"{prefix}.lora_B.weight"] = lora.TensorMetadata(
                "bfloat16", (64, 16), True
            )
            weight_map[f"{module}.weight"] = "model-00001.safetensors"
        self.base_index.write_text(
            json.dumps({"metadata": {"total_size": 1}, "weight_map": weight_map}),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_create_then_validate_frozen_manifest(self) -> None:
        manifest_path = self.adapter_dir / "adapter_manifest.json"
        with mock.patch.object(
            lora, "_load_tensor_metadata", return_value=self.tensors
        ):
            created = lora.create_adapter_manifest(
                self.adapter_dir, self.base_index, manifest_path
            )
            result = lora.validate_peft_adapter(
                self.adapter_dir,
                manifest_path,
                created["manifest_sha256"],
                self.base_index,
            )
        self.assertEqual(result.tensor_count, 496)
        self.assertEqual(result.module_count, 248)
        self.assertEqual(result.matched_base_modules, 248)
        self.assertEqual(result.target_module_count, 12)
        self.assertEqual(result.rank, 16)
        self.assertEqual(result.tensor_dtype, "bfloat16")
        self.assertEqual(
            result.manifest_sha256,
            hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        )

    def test_manifest_sha_is_required_before_artifact_inspection(self) -> None:
        manifest_path = self.adapter_dir / "adapter_manifest.json"
        with mock.patch.object(
            lora, "_load_tensor_metadata", return_value=self.tensors
        ):
            lora.create_adapter_manifest(
                self.adapter_dir, self.base_index, manifest_path
            )
            with self.assertRaisesRegex(ValueError, "manifest SHA-256 mismatch"):
                lora.validate_peft_adapter(
                    self.adapter_dir,
                    manifest_path,
                    "0" * 64,
                    self.base_index,
                )

    def test_text_only_base_index_must_match_all_248_modules(self) -> None:
        base_names = lora._base_weight_names(
            json.loads(self.base_index.read_text(encoding="utf-8"))
        )
        base_names.remove("model.layers.0.mlp.gate_proj.weight")
        with self.assertRaisesRegex(
            ValueError, "does not match the text-only base index"
        ):
            lora._validate_tensor_inventory(
                self.tensors, self.targets, base_names, "bfloat16"
            )

    def test_non_finite_and_mixed_dtype_tensors_are_rejected(self) -> None:
        base_names = lora._base_weight_names(
            json.loads(self.base_index.read_text(encoding="utf-8"))
        )
        first = next(iter(self.tensors))
        non_finite = dict(self.tensors)
        original = non_finite[first]
        non_finite[first] = lora.TensorMetadata(
            original.dtype, original.shape, False
        )
        with self.assertRaisesRegex(ValueError, "NaN or infinity"):
            lora._validate_tensor_inventory(
                non_finite, self.targets, base_names, "bfloat16"
            )

        mixed = dict(self.tensors)
        mixed[first] = lora.TensorMetadata("float32", original.shape, True)
        with self.assertRaisesRegex(ValueError, "must use one dtype"):
            lora._validate_tensor_inventory(
                mixed, self.targets, base_names, None
            )

    def test_rank_and_target_count_are_fixed(self) -> None:
        config = json.loads(
            (self.adapter_dir / "adapter_config.json").read_text(encoding="utf-8")
        )
        config["r"] = 8
        with self.assertRaisesRegex(ValueError, "must be 16"):
            lora._validate_adapter_config(config)
        config["r"] = 16
        config["target_modules"].pop()
        with self.assertRaisesRegex(ValueError, "exactly 12"):
            lora._validate_adapter_config(config)


if __name__ == "__main__":
    unittest.main()
