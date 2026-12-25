#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
source "$ROOT_DIR/scripts/lib/load_project_env.sh"
load_diagvul_project_env "$ROOT_DIR"
LOG_DIR="${ROOT_DIR}/logs/vllm"
PID_DIR="${ROOT_DIR}/tmp/cwe_vllm/pids"
if [[ -z "${VLLM_BIN:-}" ]]; then
  VLLM_BIN="$(conda run -n vllm which vllm | awk 'NF {path=$0} END {print path}')"
fi
if [[ ! -x "$VLLM_BIN" ]]; then
  echo "vllm executable not found; set VLLM_BIN or install vllm in conda env 'vllm'" >&2
  exit 1
fi
CONFIG_PATH="${DIAGVUL_MODEL_CONFIG:-configs/annotate/models.yaml}"
mkdir -p "$LOG_DIR" "$PID_DIR"

read_cfg() {
  conda run -n vllm python -c '
from pathlib import Path
import sys
import os
import yaml

cfg = yaml.safe_load(Path(sys.argv[1]).read_text()) or {}
value = cfg
for part in sys.argv[2].split("."):
    value = value[part]
if isinstance(value, str):
    value = os.path.expandvars(value)
    if "$" in value:
        raise ValueError(f"unresolved environment variable in {sys.argv[2]}: {value}")
print(value)
' "$CONFIG_PATH" "$1"
}

read_cfg_json() {
  conda run -n vllm python -c '
from pathlib import Path
import json
import sys
import yaml

cfg = yaml.safe_load(Path(sys.argv[1]).read_text()) or {}
value = cfg
for part in sys.argv[2].split("."):
    value = value[part]
print(json.dumps(value, ensure_ascii=False, separators=(",", ":")))
' "$CONFIG_PATH" "$1"
}

service_pid() {
  local model_path="$1"
  local port="$2"
  pgrep -f "vllm serve ${model_path} .*--port ${port}" | head -n 1 || true
}

start_embedding() {
  local port gpu model model_path max_len gpu_mem
  port="$(read_cfg models.cwe-embedding.service.port)"
  gpu="$(read_cfg models.cwe-embedding.service.gpu)"
  model="$(read_cfg models.cwe-embedding.model)"
  model_path="$(read_cfg models.cwe-embedding.model_path)"
  max_len="$(read_cfg models.cwe-embedding.service.max_model_len)"
  gpu_mem="$(read_cfg models.cwe-embedding.service.gpu_memory_utilization)"
  if [[ -f "$PID_DIR/embedding.pid" ]] && kill -0 "$(cat "$PID_DIR/embedding.pid")" 2>/dev/null; then
    echo "embedding already running pid=$(cat "$PID_DIR/embedding.pid")"
    return
  fi
  CUDA_VISIBLE_DEVICES="$gpu" setsid -f "$VLLM_BIN" serve "$model_path" \
      --served-model-name "$model" \
      --runner pooling \
      --convert embed \
      --host 127.0.0.1 \
      --port "$port" \
      --max-model-len "$max_len" \
      --gpu-memory-utilization "$gpu_mem" \
    >"$LOG_DIR/embedding.log" 2>&1
  sleep 1
  service_pid "$model_path" "$port" > "$PID_DIR/embedding.pid"
}

start_reranker() {
  local port gpu model model_path max_len gpu_mem hf_overrides chat_template
  port="$(read_cfg models.cwe-reranker.service.port)"
  gpu="$(read_cfg models.cwe-reranker.service.gpu)"
  model="$(read_cfg models.cwe-reranker.model)"
  model_path="$(read_cfg models.cwe-reranker.model_path)"
  max_len="$(read_cfg models.cwe-reranker.service.max_model_len)"
  gpu_mem="$(read_cfg models.cwe-reranker.service.gpu_memory_utilization)"
  hf_overrides="$(read_cfg_json models.cwe-reranker.hf_overrides)"
  chat_template="$(read_cfg models.cwe-reranker.service.chat_template)"
  if [[ ! -f "$chat_template" ]]; then
    echo "reranker chat template not found: $chat_template" >&2
    exit 1
  fi
  if [[ -f "$PID_DIR/reranker.pid" ]] && kill -0 "$(cat "$PID_DIR/reranker.pid")" 2>/dev/null; then
    echo "reranker already running pid=$(cat "$PID_DIR/reranker.pid")"
    return
  fi
  CUDA_VISIBLE_DEVICES="$gpu" setsid -f "$VLLM_BIN" serve "$model_path" \
      --served-model-name "$model" \
      --runner pooling \
      --convert classify \
      --host 127.0.0.1 \
      --port "$port" \
      --max-model-len "$max_len" \
      --hf-overrides "$hf_overrides" \
      --chat-template "$chat_template" \
      --gpu-memory-utilization "$gpu_mem" \
    >"$LOG_DIR/reranker.log" 2>&1
  sleep 1
  service_pid "$model_path" "$port" > "$PID_DIR/reranker.pid"
}

case "${1:-all}" in
  embedding) start_embedding ;;
  reranker) start_reranker ;;
  all) start_embedding; start_reranker ;;
  *) echo "usage: $0 [embedding|reranker|all]" >&2; exit 2 ;;
esac
