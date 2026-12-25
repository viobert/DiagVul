#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
source "$ROOT_DIR/scripts/lib/load_project_env.sh"
load_diagvul_project_env "$ROOT_DIR"
CONFIG_PATH="${DIAGVUL_MODEL_CONFIG:-configs/annotate/models.yaml}"

conda run -n vllm python -c '
from pathlib import Path
import importlib.metadata as md
import json
import os
import sys
import yaml

cfg = yaml.safe_load(Path(sys.argv[1]).read_text()) or {}
models = cfg.get("models") or {}
checks = {
    "pip": md.version("pip"),
    "vllm": md.version("vllm"),
    "torch": md.version("torch"),
    "httpx": md.version("httpx"),
    "openai": md.version("openai"),
    "pyyaml": md.version("PyYAML"),
    "embedding_model_path": models["cwe-embedding"].get("model_path"),
    "reranker_model_path": models["cwe-reranker"].get("model_path"),
}
for key in ["cwe-embedding", "cwe-reranker"]:
    raw_path = os.path.expandvars(str(models[key].get("model_path") or "").strip())
    if not raw_path:
        raise ValueError(f"{key}.model_path is required in {sys.argv[1]}")
    if "$" in raw_path:
        raise ValueError(f"{key}.model_path contains an unresolved environment variable: {raw_path}")
    path = Path(raw_path)
    if not path.exists():
        raise FileNotFoundError(f"{key}.model_path not found: {path}")
    profile_key = key.replace("-", "_")
    checks[f"{profile_key}_resolved_model_path"] = str(path)
print(json.dumps(checks, ensure_ascii=False, indent=2))
' "$CONFIG_PATH"
