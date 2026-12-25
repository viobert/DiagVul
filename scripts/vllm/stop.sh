#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
source "$ROOT_DIR/scripts/lib/load_project_env.sh"
load_diagvul_project_env "$ROOT_DIR"
PID_DIR="${ROOT_DIR}/tmp/cwe_vllm/pids"
CONFIG_PATH="${DIAGVUL_MODEL_CONFIG:-configs/annotate/models.yaml}"

read_cfg() {
  conda run -n vllm python -c '
from pathlib import Path
import sys
import yaml

cfg = yaml.safe_load(Path(sys.argv[1]).read_text()) or {}
value = cfg
for part in sys.argv[2].split("."):
    value = value[part]
print(value)
' "$CONFIG_PATH" "$1"
}

service_pid() {
  local name="$1"
  local profile model_path port pid_file
  pid_file="$PID_DIR/${name}.pid"
  if [[ -f "$pid_file" ]]; then
    local pid
    pid="$(cat "$pid_file")"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      echo "$pid"
      return
    fi
  fi
  case "$name" in
    embedding) profile="cwe-embedding" ;;
    reranker) profile="cwe-reranker" ;;
    *) echo "unknown service: $name" >&2; return 2 ;;
  esac
  model_path="$(read_cfg "models.${profile}.model_path")"
  port="$(read_cfg "models.${profile}.service.port")"
  pgrep -f "vllm serve ${model_path} .*--port ${port}" | head -n 1 || true
}

kill_process_group() {
  local name="$1"
  local pid="$2"
  local pgid
  pgid="$(ps -o pgid= -p "$pid" | tr -d ' ')"
  if [[ -z "$pgid" ]]; then
    echo "$name pid=$pid has no process group"
    return
  fi
  kill -TERM -- "-$pgid" 2>/dev/null || true
  for _ in {1..20}; do
    if ! ps -o pgid= -g "$pgid" >/dev/null 2>&1; then
      echo "stopped $name pgid=$pgid"
      return
    fi
    sleep 0.5
  done
  kill -KILL -- "-$pgid" 2>/dev/null || true
  echo "force-stopped $name pgid=$pgid"
}

stop_one() {
  local name="$1"
  local pid_file="$PID_DIR/${name}.pid"
  local pid
  pid="$(service_pid "$name")"
  if [[ -z "$pid" ]]; then
    echo "$name not running"
    rm -f "$pid_file"
    return
  fi
  if kill -0 "$pid" 2>/dev/null; then
    kill_process_group "$name" "$pid"
  else
    echo "$name pid file was stale"
  fi
  rm -f "$pid_file"
}

case "${1:-all}" in
  embedding) stop_one embedding ;;
  reranker) stop_one reranker ;;
  all) stop_one embedding; stop_one reranker ;;
  *) echo "usage: $0 [embedding|reranker|all]" >&2; exit 2 ;;
esac
