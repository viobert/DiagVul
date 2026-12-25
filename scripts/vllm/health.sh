#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
source "$ROOT_DIR/scripts/lib/load_project_env.sh"
load_diagvul_project_env "$ROOT_DIR"

conda run -n agent python -c '
import asyncio
from pathlib import Path

from diagvul.annotate.config import load_annotate_config
from diagvul.annotate.cwe.retrieval_runtime import CweRetrievalRuntime
from diagvul.annotate.llm.providers import ProviderRegistry

async def main():
    cfg = load_annotate_config(
        Path("configs/annotate/pipeline.yaml"),
        dataset_path=Path("."),
        output_root=Path("."),
        require_profile_files=True,
        require_api_key_values=False,
    )
    runtime = CweRetrievalRuntime(config=cfg, providers=ProviderRegistry(cfg))
    try:
        print(await runtime.check_services())
    finally:
        await runtime.aclose()

asyncio.run(main())
'
