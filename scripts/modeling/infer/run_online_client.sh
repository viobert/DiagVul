#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)"
# shellcheck source=../lib/runtime.sh
source "${ROOT_DIR}/scripts/modeling/lib/runtime.sh"

CONFIG_PATH="${1:-}"
RUN_ID="${2:-}"
MODE_ARG="${3:-}"

usage() {
  diagvul_die "usage: $0 CONFIG_PATH RUN_ID [--resume|--preflight-only|--rebuild-preflight-cache]"
}

[[ -n "$CONFIG_PATH" && -n "$RUN_ID" ]] || usage
(( $# <= 3 )) || usage
[[ -z "$MODE_ARG" || "$MODE_ARG" =~ ^(--resume|--preflight-only|--rebuild-preflight-cache)$ ]] || usage
diagvul_validate_run_id "$RUN_ID"
diagvul_load_config "$ROOT_DIR" "$CONFIG_PATH" "$RUN_ID"

diagvul_require_var DIAGVUL_INFER_CLIENT_CONDA_ENV
diagvul_activate_conda "$ROOT_DIR" "$DIAGVUL_INFER_CLIENT_CONDA_ENV"
diagvul_raise_nofile_limit
export PYTHONPATH="${ROOT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

COMMAND=(
  python -m diagvul.modeling.infer.online_label
  --project-root "$ROOT_DIR"
  --config "$DIAGVUL_INFER_LOADED_CONFIG_PATH"
  --run-id "$RUN_ID"
)
if [[ -n "$MODE_ARG" ]]; then
  COMMAND+=("$MODE_ARG")
  if [[ "$MODE_ARG" == "--rebuild-preflight-cache" ]]; then
    COMMAND+=(--preflight-only)
  fi
fi

exec "${COMMAND[@]}"
