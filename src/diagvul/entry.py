"""Lazy public command router; requesting help never loads a model or dataset."""
from __future__ import annotations
import argparse
import importlib
import sys

COMMANDS = {
    "data": "diagvul.cli",
    "annotate": "diagvul.annotate.cli",
    "collect": "diagvul.collection.cli",
    "infer": "diagvul.inference.runner",
    "prepare-training": "diagvul.training.recipes",
    "prepare-prompts": "diagvul.annotate.offline.prompt_jsonl",
    "train": "diagvul.training.launch",
    "model": "diagvul.modeling.infer.runtime_spec",
    "evaluate-binary": "diagvul.modeling.eval.binary_metrics",
    "evaluate-structured-fixed": "diagvul.modeling.eval.fixed_reference",
    "evaluate-structured": "diagvul.modeling.eval.structured_vulnerability",
}

def main(argv: list[str] | None = None) -> int | None:
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="diagvul", description="DiagVul research workflows")
    parser.add_argument("command", choices=sorted(COMMANDS))
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    if not args or args[0] in {"-h", "--help"}:
        parser.print_help()
        return 0
    if args[0] not in COMMANDS:
        parser.error(f"unknown command: {args[0]}")
    module = importlib.import_module(COMMANDS[args[0]])
    previous = sys.argv
    try:
        sys.argv = [f"diagvul {args[0]}", *args[1:]]
        return module.main()
    finally:
        sys.argv = previous
