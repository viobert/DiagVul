#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)"
ACTION="${1:-}"
CONFIG_PATH="${2:-}"
RUN_ID="${3:-}"

usage() {
  echo "usage: $0 {preflight|rebuild-preflight|start|start-resume|status|infer|infer-resume|stop|run|run-resume} CONFIG_PATH RUN_ID" >&2
  exit 2
}

[[ "$ACTION" =~ ^(preflight|rebuild-preflight|start|start-resume|status|infer|infer-resume|stop|run|run-resume)$ ]] || usage
[[ -n "$CONFIG_PATH" && -n "$RUN_ID" && $# == 3 ]] || usage
[[ "$RUN_ID" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || usage

client() {
  local -a command=("$ROOT_DIR/scripts/modeling/infer/run_online_client.sh" "$CONFIG_PATH" "$RUN_ID")
  case "$1" in
    preflight) command+=(--preflight-only) ;;
    rebuild-preflight) command+=(--rebuild-preflight-cache) ;;
    infer-resume) command+=(--resume) ;;
    infer) ;;
    *) echo "invalid internal client action: $1" >&2; return 2 ;;
  esac
  "${command[@]}"
}

server() {
  "$ROOT_DIR/scripts/modeling/infer/vllm_online.sh" "$1" "$CONFIG_PATH" "$RUN_ID"
}

run_pipeline() {
  local infer_action="$1"
  local server_action="start"
  if [[ "$infer_action" == "infer-resume" ]]; then
    server_action="start-resume"
  else
    client preflight
  fi
  server "$server_action"
  cleanup() {
    trap - EXIT INT TERM
    server stop 2>/dev/null || true
  }
  trap cleanup EXIT INT TERM
  client "$infer_action"
  server stop
  trap - EXIT INT TERM
}

case "$ACTION" in
  preflight) client preflight ;;
  rebuild-preflight) client rebuild-preflight ;;
  start|start-resume|status|stop) server "$ACTION" ;;
  infer) client infer ;;
  infer-resume) client infer-resume ;;
  run) run_pipeline infer ;;
  run-resume) run_pipeline infer-resume ;;
esac
