"""Fine-tune Qwen3.5-9B with LLaMA-Factory and Megatron Bridge."""

import argparse
import json
import math
import os
from pathlib import Path
import sys

import pyarrow.parquet as pq
import yaml


def configure(args):
    config = yaml.safe_load(Path(__file__).with_name("qwen35.yaml").read_text())
    extra = config.pop("extra_config")
    packed = args.packed_dir.resolve()
    parquet = packed / "training.parquet"
    packs = pq.read_metadata(parquet).num_rows
    accumulation = config["gradient_accumulation_steps"]
    output = args.output_dir.resolve()
    config.update(
        model_name_or_path=str(args.model.resolve()),
        megatron_pretrained_checkpoint=str(args.base_checkpoint.resolve()),
        dataset_dir=str(args.dataset_dir.resolve()),
        output_dir=str(output / "checkpoints"),
        extra_config=str(output / "extra.json"),
        save_steps=math.ceil(packs / accumulation),
        max_steps=math.ceil(packs * config["num_train_epochs"] / accumulation),
        warmup_steps=args.warmup_steps,
    )
    extra["dataset.packed_sequence_specs.packed_train_data_path"] = str(parquet)
    extra["dataset.packed_sequence_specs.packed_metadata_path"] = str(packed / "metadata.json")
    if args.stage1:
        checkpoints = args.stage1.resolve() / "checkpoints"
        step = yaml.safe_load((args.stage1 / "train.yaml").read_text())["max_steps"]
        checkpoint = checkpoints / f"iter_{step:07d}"
        if not checkpoint.is_dir():
            raise FileNotFoundError(checkpoint)
        config["learning_rate"] = 0.00005
        extra.update({
            "checkpoint.load": str(checkpoints),
            "checkpoint.ckpt_step": step,
            "checkpoint.load_optim": False,
            "checkpoint.load_rng": False,
        })
    return config, extra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--packed-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--warmup-steps", type=int, required=True)
    parser.add_argument("--stage1", type=Path, help="Stage 1 output directory for weights-only initialization.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config, extra = configure(args)
    if args.dry_run:
        print(yaml.safe_dump({"train": config, "extra": extra}, sort_keys=False))
        return

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "extra.json").write_text(json.dumps(extra, indent=2))
    train_yaml = output / "train.yaml"
    train_yaml.write_text(yaml.safe_dump(config, sort_keys=False))
    os.environ.update(
        FORCE_TORCHRUN="1", NPROC_PER_NODE="8", USE_MEGATRON_BRIDGE="1",
        MASTER_ADDR="127.0.0.1", CUDA_DEVICE_MAX_CONNECTIONS="1",
        NVTE_FLASH_ATTN="1", NVTE_FUSED_ATTN="0", NVTE_UNFUSED_ATTN="0",
        TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        WANDB_MODE="disabled",
        MEGATRON_BRIDGE_PEFT_WEIGHTS_ONLY_WARM_START="1" if args.stage1 else "0",
    )
    os.environ.setdefault("MASTER_PORT", "29501")
    from llamafactory.cli import main as train

    sys.argv = ["llamafactory-cli", "train", str(train_yaml)]
    train()


if __name__ == "__main__":
    main()
