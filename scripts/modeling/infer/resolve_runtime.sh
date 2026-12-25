#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)"
# shellcheck source=../lib/runtime.sh
source "${ROOT_DIR}/scripts/modeling/lib/runtime.sh"

CONFIG_PATH="${1:-}"
RUN_ID="${2:-}"
[[ -n "$CONFIG_PATH" && -n "$RUN_ID" && $# == 2 ]] || \
  diagvul_die "usage: $0 CONFIG_PATH RUN_ID"
diagvul_validate_run_id "$RUN_ID"
diagvul_load_config "$ROOT_DIR" "$CONFIG_PATH" "$RUN_ID"

if [[ "$DIAGVUL_INFER_RESOLVED_CONFIG_PATH" == *.toml ]]; then
  python - "$DIAGVUL_INFER_RESOLVED_CONFIG_PATH" <<'PY'
import json
import sys
import tomllib
from pathlib import Path

with Path(sys.argv[1]).open("rb") as handle:
    print(json.dumps(tomllib.load(handle), indent=2, sort_keys=True))
PY
else
  python -m json.tool "$DIAGVUL_INFER_RESOLVED_CONFIG_PATH"
fi
