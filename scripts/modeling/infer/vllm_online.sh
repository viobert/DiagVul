#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)"
# shellcheck source=../lib/runtime.sh
source "${ROOT_DIR}/scripts/modeling/lib/runtime.sh"

ACTION="${1:-}"
CONFIG_PATH="${2:-}"
RUN_ID="${3:-}"

usage() {
  diagvul_die "usage: $0 {start|start-resume|stop|status} CONFIG_PATH RUN_ID"
}

[[ "$ACTION" =~ ^(start|start-resume|stop|status)$ ]] || usage
[[ -n "$CONFIG_PATH" && -n "$RUN_ID" ]] || usage
(( $# == 3 )) || usage
diagvul_validate_run_id "$RUN_ID"
diagvul_load_config "$ROOT_DIR" "$CONFIG_PATH" "$RUN_ID"

REQUIRED_VARS=(DIAGVUL_INFER_LOG_ROOT DIAGVUL_INFER_TMP_ROOT)
if [[ "$ACTION" == "start" || "$ACTION" == "start-resume" ]]; then
  REQUIRED_VARS+=(
    DIAGVUL_INFER_MODEL_PATH DIAGVUL_INFER_TOKENIZER_PATH DIAGVUL_INFER_SERVED_MODEL_NAME
    DIAGVUL_INFER_BASE_SERVED_MODEL_NAME DIAGVUL_INFER_LORA_ENABLED
    DIAGVUL_INFER_MODEL_REVISION DIAGVUL_INFER_TOKENIZER_REVISION
    DIAGVUL_INFER_MODEL_MANIFEST_PATH DIAGVUL_INFER_MODEL_MANIFEST_SHA256
    DIAGVUL_INFER_TASK_CONFIG_PATH
    DIAGVUL_INFER_VLLM_CONDA_ENV DIAGVUL_INFER_EXPECTED_VLLM_VERSION DIAGVUL_INFER_EXPECTED_TORCH_CUDA
    DIAGVUL_INFER_NCCL_NET
    DIAGVUL_INFER_LANGUAGE_MODEL_ONLY DIAGVUL_INFER_TRUST_REMOTE_CODE DIAGVUL_INFER_NOFILE_LIMIT
    DIAGVUL_INFER_CUDA_DEVICES DIAGVUL_INFER_DP_SIZE DIAGVUL_INFER_TP_SIZE DIAGVUL_INFER_API_SERVER_COUNT
    DIAGVUL_INFER_HOST DIAGVUL_INFER_PORT DIAGVUL_INFER_VLLM_DTYPE DIAGVUL_INFER_DP_BACKEND
    DIAGVUL_INFER_MAX_MODEL_LEN DIAGVUL_INFER_MAX_NUM_SEQS DIAGVUL_INFER_MAX_NUM_BATCHED_TOKENS
    DIAGVUL_INFER_GPU_MEMORY_UTILIZATION DIAGVUL_INFER_ENABLE_PREFIX_CACHING
    DIAGVUL_INFER_LOGPROBS_MODE DIAGVUL_INFER_MAMBA_CACHE_MODE
    DIAGVUL_INFER_VLLM_GENERATION_CONFIG DIAGVUL_INFER_HF_OVERRIDES_JSON
    DIAGVUL_INFER_MODEL_CLASS_OVERRIDES_JSON
    DIAGVUL_INFER_THINKING_ENABLED
    DIAGVUL_INFER_BUSY_GPU_LIMIT_MIB
    DIAGVUL_INFER_READY_TIMEOUT_SECONDS DIAGVUL_INFER_STOP_TIMEOUT_SECONDS DIAGVUL_INFER_SEED
  )
  REQUIRED_VARS+=(
    DIAGVUL_INFER_RESOLVED_CONFIG_PATH DIAGVUL_INFER_RESOLVED_CONFIG_SHA256
    DIAGVUL_INFER_RUNTIME_PROTOCOL_SHA256 DIAGVUL_INFER_RUNTIME_EXECUTION_SHA256
  )
elif [[ "$ACTION" == "stop" ]]; then
  REQUIRED_VARS+=(DIAGVUL_INFER_STOP_TIMEOUT_SECONDS)
fi
for name in "${REQUIRED_VARS[@]}"; do
  diagvul_require_var "$name"
done
if [[ "${DIAGVUL_INFER_LORA_ENABLED:-false}" == "true" && \
      ( "$ACTION" == "start" || "$ACTION" == "start-resume" ) ]]; then
  for name in DIAGVUL_INFER_LORA_ADAPTER_PATH DIAGVUL_INFER_LORA_ADAPTER_NAME \
    DIAGVUL_INFER_LORA_ADAPTER_MANIFEST_PATH DIAGVUL_INFER_LORA_ADAPTER_MANIFEST_SHA256 \
    DIAGVUL_INFER_LORA_MAX_RANK DIAGVUL_INFER_LORA_DTYPE; do
    diagvul_require_var "$name"
  done
fi
[[ -v DIAGVUL_INFER_REASONING_EFFORT && -v DIAGVUL_INFER_REASONING_PARSER ]] || \
  diagvul_die "resolved config must declare reasoning effort/parser fields"

LOG_ROOT="$(diagvul_resolve_path "$ROOT_DIR" "$DIAGVUL_INFER_LOG_ROOT")"
TMP_ROOT="$(diagvul_resolve_path "$ROOT_DIR" "$DIAGVUL_INFER_TMP_ROOT")"
diagvul_require_project_path "$ROOT_DIR" "$LOG_ROOT"
diagvul_require_project_path "$ROOT_DIR" "$TMP_ROOT"
RUN_LOG_DIR="${LOG_ROOT}/${RUN_ID}"
RUN_TMP_DIR="${TMP_ROOT}/${RUN_ID}"
LOG_PATH="${RUN_LOG_DIR}/server.log"
COMMAND_PATH="${RUN_LOG_DIR}/server.command.txt"
ENVIRONMENT_PATH="${RUN_LOG_DIR}/server.environment.json"
CURRENT_ENVIRONMENT_PATH="${RUN_LOG_DIR}/server.environment.current.json"
PID_PATH="${RUN_TMP_DIR}/server.pid"

select_resume_artifact_paths() {
  [[ -f "${RUN_LOG_DIR}/server.log" ]] || \
    diagvul_die "initial server log is missing; cannot resume run: $RUN_LOG_DIR"
  [[ -f "${RUN_LOG_DIR}/server.command.txt" ]] || \
    diagvul_die "initial server command is missing; cannot resume run: $RUN_LOG_DIR"
  [[ -f "${RUN_LOG_DIR}/server.environment.json" ]] || \
    diagvul_die "initial server environment is missing; cannot resume run: $RUN_LOG_DIR"
  local attempt=2
  while [[ -e "${RUN_LOG_DIR}/attempt-${attempt}" ]]; do
    ((attempt += 1))
  done
  local attempt_dir="${RUN_LOG_DIR}/attempt-${attempt}"
  LOG_PATH="${attempt_dir}/server.log"
  COMMAND_PATH="${attempt_dir}/server.command.txt"
  ENVIRONMENT_PATH="${attempt_dir}/server.environment.json"
}

update_current_environment_link() {
  local target temporary
  target="$(realpath --relative-to="$RUN_LOG_DIR" "$ENVIRONMENT_PATH")"
  temporary="${CURRENT_ENVIRONMENT_PATH}.tmp.$$"
  [[ "$target" != ../* && "$target" != /* ]] || \
    diagvul_die "server environment link target escaped run log directory"
  ln -s -- "$target" "$temporary"
  mv -Tf -- "$temporary" "$CURRENT_ENVIRONMENT_PATH"
}

is_running() {
  [[ -f "$PID_PATH" ]] || return 1
  local pid
  pid="$(<"$PID_PATH")"
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  kill -0 "$pid" 2>/dev/null
}

activate_and_validate_server_env() {
  diagvul_activate_conda "$ROOT_DIR" "$DIAGVUL_INFER_VLLM_CONDA_ENV"
  EXPECTED_VLLM_VERSION="$DIAGVUL_INFER_EXPECTED_VLLM_VERSION" \
    EXPECTED_TORCH_CUDA="$DIAGVUL_INFER_EXPECTED_TORCH_CUDA" \
    python - <<'PY'
import os
from importlib.metadata import version

import torch
import vllm

expected_vllm = os.environ["EXPECTED_VLLM_VERSION"]
expected_cuda = os.environ["EXPECTED_TORCH_CUDA"]
actual_vllm = version("vllm")
actual_cuda = torch.version.cuda
if actual_vllm != expected_vllm:
    raise SystemExit(f"vLLM mismatch: expected={expected_vllm}, actual={actual_vllm}")
if actual_cuda != expected_cuda:
    raise SystemExit(f"PyTorch CUDA mismatch: expected={expected_cuda}, actual={actual_cuda}")
print(f"validated vllm={actual_vllm} torch={torch.__version__} torch_cuda={actual_cuda}")
PY
}

validate_hf_overrides_json() {
  DIAGVUL_INFER_RAW_HF_OVERRIDES_JSON="$DIAGVUL_INFER_HF_OVERRIDES_JSON" python - <<'PY'
import json
import os

raw = os.environ["DIAGVUL_INFER_RAW_HF_OVERRIDES_JSON"]
try:
    value = json.loads(raw)
except json.JSONDecodeError as exc:
    raise SystemExit(f"DIAGVUL_INFER_HF_OVERRIDES_JSON is invalid JSON: {exc}") from exc
if not isinstance(value, dict):
    raise SystemExit("DIAGVUL_INFER_HF_OVERRIDES_JSON must encode an object")
canonical = json.dumps(
    value,
    ensure_ascii=False,
    sort_keys=True,
    separators=(",", ":"),
    allow_nan=False,
)
if raw != canonical:
    raise SystemExit(
        "DIAGVUL_INFER_HF_OVERRIDES_JSON must use canonical sorted compact JSON"
    )
PY
}

validate_model_class_overrides_json() {
  DIAGVUL_INFER_RAW_MODEL_CLASS_OVERRIDES_JSON="$DIAGVUL_INFER_MODEL_CLASS_OVERRIDES_JSON" \
  PYTHONPATH="${ROOT_DIR}/src" python - <<'PY'
import json
import os

from diagvul.modeling.infer.model_class_overrides import validate_model_class_overrides

raw = os.environ["DIAGVUL_INFER_RAW_MODEL_CLASS_OVERRIDES_JSON"]
try:
    value = json.loads(raw)
except json.JSONDecodeError as exc:
    raise SystemExit(
        f"DIAGVUL_INFER_MODEL_CLASS_OVERRIDES_JSON is invalid JSON: {exc}"
    ) from exc
value = validate_model_class_overrides(
    value,
    location="DIAGVUL_INFER_MODEL_CLASS_OVERRIDES_JSON",
)
canonical = json.dumps(
    value,
    ensure_ascii=False,
    sort_keys=True,
    separators=(",", ":"),
    allow_nan=False,
)
if raw != canonical:
    raise SystemExit(
        "DIAGVUL_INFER_MODEL_CLASS_OVERRIDES_JSON must use canonical sorted compact JSON"
    )
PY
}

resolve_strategy_server_requirements() {
  local task_config_path="$1"
  local requirements_dump
  requirements_dump="$(mktemp "${TMPDIR:-/tmp}/diagvul-server-requirements.XXXXXX")"
  if ! PYTHONPATH="${ROOT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}" \
    python -m diagvul.modeling.infer.server_requirements \
      --project-root "$ROOT_DIR" \
      --task-config "$task_config_path" \
      --logprobs-mode "$DIAGVUL_INFER_LOGPROBS_MODE" \
      --thinking-enabled "$DIAGVUL_INFER_THINKING_ENABLED" \
      --reasoning-parser "$DIAGVUL_INFER_REASONING_PARSER" \
      --format env0 >"$requirements_dump"; then
    rm -f "$requirements_dump"
    diagvul_die "failed to resolve strategy-declared server requirements"
  fi
  while IFS= read -r -d '' variable_name && IFS= read -r -d '' variable_value; do
    printf -v "$variable_name" '%s' "$variable_value"
    export "$variable_name"
  done <"$requirements_dump"
  rm -f "$requirements_dump"
  diagvul_require_var DIAGVUL_INFER_SERVER_STRATEGY_ID
  diagvul_require_bool DIAGVUL_INFER_SERVER_REQUIRES_LOGPROBS
  diagvul_require_bool DIAGVUL_INFER_SERVER_REQUIRES_RETURN_TOKEN_IDS
  diagvul_require_bool DIAGVUL_INFER_SERVER_REQUIRES_TOKENIZER_EOS_IDENTITY
  diagvul_require_var DIAGVUL_INFER_SERVER_REASONING_MODE
  [[ -v DIAGVUL_INFER_SERVER_REASONING_PARSER ]] || \
    diagvul_die "resolver omitted DIAGVUL_INFER_SERVER_REASONING_PARSER"
  [[ -v DIAGVUL_INFER_SERVER_STRUCTURED_OUTPUTS_CONFIG_JSON ]] || \
    diagvul_die "resolver omitted DIAGVUL_INFER_SERVER_STRUCTURED_OUTPUTS_CONFIG_JSON"
}

validate_topology_and_gpus() {
  diagvul_require_positive_int DIAGVUL_INFER_DP_SIZE
  diagvul_require_positive_int DIAGVUL_INFER_TP_SIZE
  diagvul_require_positive_int DIAGVUL_INFER_API_SERVER_COUNT
  diagvul_require_positive_int DIAGVUL_INFER_PORT
  diagvul_require_positive_int DIAGVUL_INFER_MAX_MODEL_LEN
  diagvul_require_positive_int DIAGVUL_INFER_MAX_NUM_SEQS
  diagvul_require_positive_int DIAGVUL_INFER_MAX_NUM_BATCHED_TOKENS
  diagvul_require_non_negative_int DIAGVUL_INFER_BUSY_GPU_LIMIT_MIB
  diagvul_require_positive_int DIAGVUL_INFER_READY_TIMEOUT_SECONDS
  diagvul_require_positive_int DIAGVUL_INFER_STOP_TIMEOUT_SECONDS
  diagvul_require_non_negative_int DIAGVUL_INFER_SEED
  diagvul_require_positive_fraction DIAGVUL_INFER_GPU_MEMORY_UTILIZATION
  diagvul_require_bool DIAGVUL_INFER_LANGUAGE_MODEL_ONLY
  diagvul_require_bool DIAGVUL_INFER_TRUST_REMOTE_CODE
  diagvul_require_bool DIAGVUL_INFER_ENABLE_PREFIX_CACHING
  diagvul_require_bool DIAGVUL_INFER_THINKING_ENABLED
  diagvul_require_bool DIAGVUL_INFER_LORA_ENABLED
  (( DIAGVUL_INFER_PORT <= 65535 )) || diagvul_die "DIAGVUL_INFER_PORT must be <= 65535"
  [[ "$DIAGVUL_INFER_ENABLE_PREFIX_CACHING" == "false" ]] || \
    diagvul_die "binary vulnerability inference requires DIAGVUL_INFER_ENABLE_PREFIX_CACHING=false"
  [[ "$DIAGVUL_INFER_MAMBA_CACHE_MODE" == "none" ]] || \
    diagvul_die "binary vulnerability inference requires DIAGVUL_INFER_MAMBA_CACHE_MODE=none"
  [[ "$DIAGVUL_INFER_VLLM_GENERATION_CONFIG" == "vllm" ]] || \
    diagvul_die "DIAGVUL_INFER_VLLM_GENERATION_CONFIG must be vllm"
  [[ "$DIAGVUL_INFER_LANGUAGE_MODEL_ONLY" == "true" ]] || \
    diagvul_die "DIAGVUL_INFER_LANGUAGE_MODEL_ONLY must be true for this text-only server"
  if [[ "$DIAGVUL_INFER_LORA_ENABLED" == "true" ]]; then
    [[ "$DIAGVUL_INFER_LORA_ADAPTER_NAME" == "$DIAGVUL_INFER_SERVED_MODEL_NAME" ]] || \
      diagvul_die "LoRA adapter name must equal the requested served model name"
    [[ "$DIAGVUL_INFER_BASE_SERVED_MODEL_NAME" != "$DIAGVUL_INFER_SERVED_MODEL_NAME" ]] || \
      diagvul_die "LoRA adapter and base served names must differ"
    [[ "$DIAGVUL_INFER_LORA_MAX_RANK" =~ ^(1|8|16|32|64|128|256|320|512)$ ]] || \
      diagvul_die "unsupported DIAGVUL_INFER_LORA_MAX_RANK"
    [[ "$DIAGVUL_INFER_LORA_DTYPE" =~ ^(auto|bfloat16|float16)$ ]] || \
      diagvul_die "unsupported DIAGVUL_INFER_LORA_DTYPE"
  else
    [[ "$DIAGVUL_INFER_BASE_SERVED_MODEL_NAME" == "$DIAGVUL_INFER_SERVED_MODEL_NAME" ]] || \
      diagvul_die "base and requested served names must match without LoRA"
  fi
  [[ "$DIAGVUL_INFER_NCCL_NET" == "Socket" ]] || \
    diagvul_die "DIAGVUL_INFER_NCCL_NET must be exactly Socket for this host execution profile"
  if [[ "$DIAGVUL_INFER_THINKING_ENABLED" == "true" ]]; then
    [[ -n "$DIAGVUL_INFER_REASONING_EFFORT" && -n "$DIAGVUL_INFER_REASONING_PARSER" ]] || \
      diagvul_die "thinking mode requires reasoning effort and parser"
  else
    [[ -z "$DIAGVUL_INFER_REASONING_EFFORT" && -z "$DIAGVUL_INFER_REASONING_PARSER" ]] || \
      diagvul_die "no-think mode requires empty reasoning effort and parser"
  fi

  local visible_count product gpu used
  local -A seen_devices=()
  IFS=',' read -r -a visible_devices <<< "$DIAGVUL_INFER_CUDA_DEVICES"
  visible_count="${#visible_devices[@]}"
  product=$((DIAGVUL_INFER_DP_SIZE * DIAGVUL_INFER_TP_SIZE))
  (( product == visible_count )) || diagvul_die \
    "DP_SIZE*TP_SIZE must equal visible GPU count: ${DIAGVUL_INFER_DP_SIZE}*${DIAGVUL_INFER_TP_SIZE} != ${visible_count}"
  for gpu in "${visible_devices[@]}"; do
    [[ "$gpu" =~ ^[0-9]+$ ]] || diagvul_die "invalid GPU index: $gpu"
    [[ -z "${seen_devices[$gpu]:-}" ]] || diagvul_die "duplicate GPU index: $gpu"
    seen_devices[$gpu]=1
    used="$(
      nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$gpu" |
        tr -d ' '
    )"
    [[ "$used" =~ ^[0-9]+$ ]] || diagvul_die "cannot read memory usage for GPU $gpu"
    if (( used > DIAGVUL_INFER_BUSY_GPU_LIMIT_MIB )); then
      diagvul_die "GPU $gpu already uses ${used} MiB; refusing to start"
    fi
  done
}

validate_live_process_environment() {
  local pid="$1"
  local expected_structured_outputs_config_json="${2:-}"
  DIAGVUL_INFER_LIVE_SERVER_PID="$pid" \
  DIAGVUL_INFER_EXPECTED_NCCL_NET="$DIAGVUL_INFER_NCCL_NET" \
  DIAGVUL_INFER_EXPECTED_HF_OVERRIDES_JSON="$DIAGVUL_INFER_HF_OVERRIDES_JSON" \
  DIAGVUL_INFER_EXPECTED_MODEL_CLASS_OVERRIDES_JSON="$DIAGVUL_INFER_MODEL_CLASS_OVERRIDES_JSON" \
  DIAGVUL_INFER_EXPECTED_PYTHONPATH="${ROOT_DIR}/src" \
  DIAGVUL_INFER_EXPECTED_STRUCTURED_OUTPUTS_CONFIG_JSON="$expected_structured_outputs_config_json" \
  DIAGVUL_INFER_EXPECTED_REASONING_PARSER="$DIAGVUL_INFER_REASONING_PARSER" \
  DIAGVUL_INFER_EXPECTED_BASE_SERVED_MODEL_NAME="$DIAGVUL_INFER_BASE_SERVED_MODEL_NAME" \
  DIAGVUL_INFER_EXPECTED_LORA_ENABLED="$DIAGVUL_INFER_LORA_ENABLED" \
  DIAGVUL_INFER_EXPECTED_LORA_ADAPTER_NAME="${DIAGVUL_INFER_LORA_ADAPTER_NAME:-}" \
  DIAGVUL_INFER_EXPECTED_LORA_ADAPTER_PATH="${LORA_ADAPTER_PATH:-}" \
  DIAGVUL_INFER_EXPECTED_LORA_MAX_RANK="${DIAGVUL_INFER_LORA_MAX_RANK:-}" \
  DIAGVUL_INFER_EXPECTED_LORA_DTYPE="${DIAGVUL_INFER_LORA_DTYPE:-}" \
    python - <<'PY'
import json
from pathlib import Path
import os

pid = os.environ["DIAGVUL_INFER_LIVE_SERVER_PID"]
expected = os.environ["DIAGVUL_INFER_EXPECTED_NCCL_NET"]
path = Path(f"/proc/{pid}/environ")
if not path.is_file():
    raise SystemExit(f"cannot inspect live vLLM environment for pid={pid}")
environment = {
    item.partition(b"=")[0].decode("utf-8", errors="strict"):
    item.partition(b"=")[2].decode("utf-8", errors="strict")
    for item in path.read_bytes().split(b"\0")
    if b"=" in item
}
actual = environment.get("NCCL_NET")
if actual != expected:
    raise SystemExit(
        f"live vLLM NCCL_NET mismatch: expected={expected!r}, actual={actual!r}"
    )

argv = [
    item.decode("utf-8", errors="strict")
    for item in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    if item
]
positions = [index for index, item in enumerate(argv) if item == "--hf-overrides"]
if len(positions) != 1 or positions[0] + 1 >= len(argv):
    raise SystemExit(
        "live vLLM argv must contain exactly one --hf-overrides value"
    )
expected_hf_overrides = os.environ["DIAGVUL_INFER_EXPECTED_HF_OVERRIDES_JSON"]
actual_hf_overrides = argv[positions[0] + 1]
if actual_hf_overrides != expected_hf_overrides:
    raise SystemExit(
        "live vLLM hf_overrides mismatch: "
        f"expected={expected_hf_overrides!r}, actual={actual_hf_overrides!r}"
    )

model_override_positions = [
    index for index, item in enumerate(argv) if item == "--model-class-overrides"
]
expected_model_overrides = os.environ[
    "DIAGVUL_INFER_EXPECTED_MODEL_CLASS_OVERRIDES_JSON"
]
if expected_model_overrides != "{}":
    if (
        len(model_override_positions) != 1
        or model_override_positions[0] + 1 >= len(argv)
    ):
        raise SystemExit(
            "live vLLM argv must contain exactly one "
            "--model-class-overrides value"
        )
    actual_model_overrides = argv[model_override_positions[0] + 1]
    if actual_model_overrides != expected_model_overrides:
        raise SystemExit(
            "live vLLM model_class_overrides mismatch: "
            f"expected={expected_model_overrides!r}, "
            f"actual={actual_model_overrides!r}"
        )
    require_model_impl_positions = [
        index for index, item in enumerate(argv) if item == "--model-impl"
    ]
    if (
        len(require_model_impl_positions) != 1
        or require_model_impl_positions[0] + 1 >= len(argv)
        or argv[require_model_impl_positions[0] + 1] != "vllm"
    ):
        raise SystemExit(
            "repo model class overrides require exactly --model-impl vllm"
        )
elif model_override_positions:
    raise SystemExit(
        "live vLLM argv must not contain --model-class-overrides "
        "when no override is configured"
    )
elif "--model-impl" in argv:
    raise SystemExit(
        "live vLLM argv must not pin --model-impl without a model class override"
    )

expected_pythonpath = os.environ["DIAGVUL_INFER_EXPECTED_PYTHONPATH"]
actual_pythonpath = environment.get("PYTHONPATH")
if actual_pythonpath != expected_pythonpath:
    raise SystemExit(
        "live vLLM PYTHONPATH mismatch: "
        f"expected={expected_pythonpath!r}, actual={actual_pythonpath!r}"
    )

structured_positions = [
    index
    for index, item in enumerate(argv)
    if item == "--structured-outputs-config"
]
expected_structured = os.environ[
    "DIAGVUL_INFER_EXPECTED_STRUCTURED_OUTPUTS_CONFIG_JSON"
]
if expected_structured:
    try:
        expected_structured_value = json.loads(expected_structured)
    except json.JSONDecodeError as exc:
        raise SystemExit(
            "expected structured outputs config is invalid JSON: "
            f"{expected_structured!r}"
        ) from exc
    if (
        not isinstance(expected_structured_value, dict)
        or set(expected_structured_value)
        not in ({"backend"}, {"backend", "enable_in_reasoning"})
        or expected_structured_value["backend"] != "xgrammar"
        or (
            "enable_in_reasoning" in expected_structured_value
            and expected_structured_value["enable_in_reasoning"] is not False
        )
    ):
        raise SystemExit(
            "unsupported resolved structured outputs config: "
            f"actual={expected_structured_value!r}"
        )
    if len(structured_positions) != 1 or structured_positions[0] + 1 >= len(argv):
        raise SystemExit(
            "live vLLM argv must contain exactly one "
            "--structured-outputs-config value for the selected strategy"
        )
    actual_structured = argv[structured_positions[0] + 1]
    if actual_structured != expected_structured:
        raise SystemExit(
            "live vLLM structured_outputs_config mismatch: "
            f"expected={expected_structured!r}, actual={actual_structured!r}"
        )
elif structured_positions:
    raise SystemExit(
        "live vLLM argv must not contain --structured-outputs-config "
    "when the selected strategy does not require one"
    )

reasoning_positions = [
    index for index, item in enumerate(argv) if item == "--reasoning-parser"
]
expected_reasoning_parser = os.environ["DIAGVUL_INFER_EXPECTED_REASONING_PARSER"]
if expected_reasoning_parser:
    if len(reasoning_positions) != 1 or reasoning_positions[0] + 1 >= len(argv):
        raise SystemExit(
            "live vLLM argv must contain exactly one --reasoning-parser value"
        )
    if argv[reasoning_positions[0] + 1] != expected_reasoning_parser:
        raise SystemExit("live vLLM reasoning parser differs from resolved config")
elif reasoning_positions:
    raise SystemExit(
        "live vLLM argv must not contain --reasoning-parser in no-think mode"
    )

def require_option(flag: str, expected: str) -> None:
    positions = [index for index, item in enumerate(argv) if item == flag]
    if len(positions) != 1 or positions[0] + 1 >= len(argv):
        raise SystemExit(f"live vLLM argv must contain {flag} exactly once")
    if argv[positions[0] + 1] != expected:
        raise SystemExit(
            f"live vLLM {flag} mismatch: expected={expected!r}, "
            f"actual={argv[positions[0] + 1]!r}"
        )

require_option(
    "--served-model-name", os.environ["DIAGVUL_INFER_EXPECTED_BASE_SERVED_MODEL_NAME"]
)
lora_enabled = os.environ["DIAGVUL_INFER_EXPECTED_LORA_ENABLED"] == "true"
lora_flags = {
    "--enable-lora",
    "--lora-modules",
    "--max-lora-rank",
    "--max-loras",
    "--max-cpu-loras",
    "--lora-dtype",
}
if lora_enabled:
    if argv.count("--enable-lora") != 1:
        raise SystemExit("live vLLM argv must enable LoRA exactly once")
    lora_spec = json.dumps(
        {
            "base_model_name": os.environ[
                "DIAGVUL_INFER_EXPECTED_BASE_SERVED_MODEL_NAME"
            ],
            "name": os.environ["DIAGVUL_INFER_EXPECTED_LORA_ADAPTER_NAME"],
            "path": os.environ["DIAGVUL_INFER_EXPECTED_LORA_ADAPTER_PATH"],
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    require_option("--lora-modules", lora_spec)
    require_option("--max-lora-rank", os.environ["DIAGVUL_INFER_EXPECTED_LORA_MAX_RANK"])
    require_option("--max-loras", "1")
    require_option("--max-cpu-loras", "1")
    require_option("--lora-dtype", os.environ["DIAGVUL_INFER_EXPECTED_LORA_DTYPE"])
else:
    present = sorted(flag for flag in lora_flags if flag in argv)
    if present:
        raise SystemExit(f"base-only vLLM argv contains LoRA flags: {present}")
PY
}

wait_for_live_process_environment() {
  local pid="$1"
  local expected_structured_outputs_config_json="${2:-}"
  local error_path attempt
  error_path="$(mktemp "${TMPDIR:-/tmp}/diagvul-live-environment.XXXXXX")"
  for attempt in $(seq 1 50); do
    if validate_live_process_environment \
      "$pid" "$expected_structured_outputs_config_json" 2>"$error_path"; then
      rm -f "$error_path"
      return
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      cat "$error_path" >&2 || true
      rm -f "$error_path"
      diagvul_die "vLLM exited before its live environment could be validated"
    fi
    sleep 0.1
  done
  cat "$error_path" >&2 || true
  rm -f "$error_path"
  diagvul_die "vLLM live environment did not stabilize within 5 seconds"
}

write_environment_manifest() {
  local output_path="$1"
  local config_sha256="$2"
  local task_config_path task_config_sha256
  task_config_path="$(diagvul_resolve_path "$ROOT_DIR" "$DIAGVUL_INFER_TASK_CONFIG_PATH")"
  [[ -f "$task_config_path" ]] || diagvul_die "task config not found: $task_config_path"
  task_config_sha256="$(sha256sum "$task_config_path" | awk '{print $1}')"

  DIAGVUL_INFER_SERVER_ENVIRONMENT_PATH="$output_path" \
  DIAGVUL_INFER_SERVER_ROOT_DIR="$ROOT_DIR" \
  DIAGVUL_INFER_SERVER_RUN_ID="$RUN_ID" \
  DIAGVUL_INFER_SERVER_CONFIG_SHA256="$config_sha256" \
  DIAGVUL_INFER_SERVER_TASK_CONFIG_PATH="$task_config_path" \
  DIAGVUL_INFER_SERVER_TASK_CONFIG_SHA256="$task_config_sha256" \
  DIAGVUL_INFER_SERVER_MODEL_PATH="$MODEL_PATH" \
  DIAGVUL_INFER_SERVER_TOKENIZER_PATH="$TOKENIZER_PATH" \
  DIAGVUL_INFER_SERVER_MODEL_MANIFEST_PATH="$MODEL_MANIFEST_PATH" \
  DIAGVUL_INFER_SERVER_COMMAND_PATH="$COMMAND_PATH" \
  DIAGVUL_INFER_SERVER_PID_PATH="$PID_PATH" \
  DIAGVUL_INFER_SERVER_LORA_ADAPTER_PATH="${LORA_ADAPTER_PATH:-}" \
  DIAGVUL_INFER_SERVER_LORA_ADAPTER_MANIFEST_PATH="${LORA_ADAPTER_MANIFEST_PATH:-}" \
  python - <<'PY'
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from importlib.metadata import distribution, version
from pathlib import Path

import torch
from transformers import AutoTokenizer
from vllm.config import ModelConfig
from vllm.transformers_utils.config import get_config


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def distribution_record(name: str) -> dict[str, object]:
    dist = distribution(name)
    dist_info = Path(str(getattr(dist, "_path", ""))).resolve()
    if not dist_info.is_dir():
        raise SystemExit(f"cannot resolve installed distribution metadata for {name}")
    required = ("METADATA", "WHEEL", "RECORD")
    missing = [filename for filename in required if not (dist_info / filename).is_file()]
    if missing:
        raise SystemExit(f"{name} distribution metadata missing: {missing}")
    files: dict[str, dict[str, object]] = {}
    for filename in (*required, "direct_url.json"):
        path = dist_info / filename
        if path.is_file():
            files[filename] = {
                "sha256": sha256_path(path),
                "size_bytes": path.stat().st_size,
            }
    aggregate = hashlib.sha256()
    for filename in sorted(files):
        aggregate.update(filename.encode("utf-8"))
        aggregate.update(b"\0")
        aggregate.update(str(files[filename]["sha256"]).encode("ascii"))
        aggregate.update(b"\n")
    return {
        "version": version(name),
        "dist_info_name": dist_info.name,
        "metadata_files": files,
        "installed_distribution_manifest_sha256": aggregate.hexdigest(),
    }


def gpu_record(index: str) -> dict[str, object]:
    query = "index,name,driver_version,memory.total,uuid"
    completed = subprocess.run(
        [
            "nvidia-smi",
            f"--query-gpu={query}",
            "--format=csv,noheader,nounits",
            "-i",
            index,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if len(lines) != 1:
        raise SystemExit(f"expected one nvidia-smi row for GPU {index}, got {lines!r}")
    fields = [field.strip() for field in lines[0].split(",", maxsplit=4)]
    if len(fields) != 5 or fields[0] != index:
        raise SystemExit(f"malformed nvidia-smi row for GPU {index}: {lines[0]!r}")
    return {
        "physical_index": int(fields[0]),
        "name": fields[1],
        "driver_version": fields[2],
        "memory_total_mib": int(fields[3]),
        "uuid": fields[4],
    }


def env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit(f"missing manifest input: {name}")
    return value


requires_logprobs = env("DIAGVUL_INFER_SERVER_REQUIRES_LOGPROBS") == "true"
requires_return_token_ids = (
    env("DIAGVUL_INFER_SERVER_REQUIRES_RETURN_TOKEN_IDS") == "true"
)
requires_tokenizer_eos_identity = (
    env("DIAGVUL_INFER_SERVER_REQUIRES_TOKENIZER_EOS_IDENTITY") == "true"
)
if requires_tokenizer_eos_identity and not requires_return_token_ids:
    raise SystemExit(
        "resolved strategy requirements are incompatible: EOS identity requires "
        "returned token IDs"
    )
if requires_logprobs and env("DIAGVUL_INFER_LOGPROBS_MODE") != "raw_logprobs":
    raise SystemExit("resolved strategy requires DIAGVUL_INFER_LOGPROBS_MODE=raw_logprobs")
raw_structured_config = os.environ.get(
    "DIAGVUL_INFER_SERVER_STRUCTURED_OUTPUTS_CONFIG_JSON", ""
)
structured_outputs_backend = None
structured_outputs_enable_in_reasoning = None
if raw_structured_config:
    structured_config = json.loads(raw_structured_config)
    if (
        not isinstance(structured_config, dict)
        or set(structured_config)
        not in ({"backend"}, {"backend", "enable_in_reasoning"})
        or structured_config["backend"] != "xgrammar"
        or (
            "enable_in_reasoning" in structured_config
            and structured_config["enable_in_reasoning"] is not False
        )
    ):
        raise SystemExit(
            "unsupported resolved structured outputs config: "
            f"{structured_config!r}"
        )
    structured_outputs_backend = structured_config["backend"]
    structured_outputs_enable_in_reasoning = structured_config.get(
        "enable_in_reasoning"
    )

thinking_enabled = env("DIAGVUL_INFER_THINKING_ENABLED") == "true"
reasoning_parser = os.environ.get("DIAGVUL_INFER_REASONING_PARSER", "").strip()
if thinking_enabled != bool(reasoning_parser):
    raise SystemExit(
        "resolved thinking mode and reasoning parser must be enabled together"
    )

requested_hf_overrides = json.loads(env("DIAGVUL_INFER_HF_OVERRIDES_JSON"))
if not isinstance(requested_hf_overrides, dict):
    raise SystemExit("DIAGVUL_INFER_HF_OVERRIDES_JSON must encode an object")
model_class_overrides = json.loads(env("DIAGVUL_INFER_MODEL_CLASS_OVERRIDES_JSON"))
if not isinstance(model_class_overrides, dict):
    raise SystemExit("DIAGVUL_INFER_MODEL_CLASS_OVERRIDES_JSON must encode an object")
# Follow vLLM ModelConfig's actual split/apply path. Dict-valued overrides are
# intentionally applied after get_config(), while scalar overrides are passed
# through get_config(). Calling get_config() with the unsplit object can produce
# a different effective nested configuration than the live engine.
flat_hf_overrides = {
    key: value
    for key, value in requested_hf_overrides.items()
    if not isinstance(value, dict)
}
dict_hf_overrides = {
    key: value
    for key, value in requested_hf_overrides.items()
    if isinstance(value, dict)
}
hf_config = get_config(
    model=Path(env("DIAGVUL_INFER_SERVER_MODEL_PATH")),
    trust_remote_code=env("DIAGVUL_INFER_TRUST_REMOTE_CODE") == "true",
    hf_overrides_kw=flat_hf_overrides,
)
if dict_hf_overrides:
    model_config_override_helper = object.__new__(ModelConfig)
    model_config_override_helper._apply_dict_overrides(
        hf_config, dict_hf_overrides
    )
effective_hf_overrides = {
    key: getattr(hf_config, key, None) for key in requested_hf_overrides
}
if effective_hf_overrides != requested_hf_overrides:
    raise SystemExit(
        "effective Hugging Face config differs from requested overrides: "
        f"requested={requested_hf_overrides!r}, "
        f"effective={effective_hf_overrides!r}"
    )


tokenizer_eos_token_id = None
if requires_tokenizer_eos_identity:
    tokenizer_path = Path(env("DIAGVUL_INFER_SERVER_TOKENIZER_PATH"))
    trust_remote_code = env("DIAGVUL_INFER_TRUST_REMOTE_CODE") == "true"
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path,
            local_files_only=True,
            trust_remote_code=trust_remote_code,
        )
    except Exception as exc:
        raise SystemExit(
            "cannot load the serving tokenizer for EOS identity: "
            f"path={tokenizer_path}, error={type(exc).__name__}: {exc}"
        ) from exc
    tokenizer_eos_token_id = tokenizer.eos_token_id
    if tokenizer_eos_token_id is not None and (
        isinstance(tokenizer_eos_token_id, bool)
        or not isinstance(tokenizer_eos_token_id, int)
        or tokenizer_eos_token_id < 0
    ):
        raise SystemExit(
            "serving tokenizer eos_token_id must be a non-negative integer or null: "
            f"actual={tokenizer_eos_token_id!r}"
        )


gpu_indices = [value.strip() for value in env("DIAGVUL_INFER_CUDA_DEVICES").split(",")]
manifest = {
    "schema_version": "diagvul.server-environment.v1",
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "run_id": env("DIAGVUL_INFER_SERVER_RUN_ID"),
    "host": {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
    },
    "software": {
        "vllm": distribution_record("vllm"),
        "torch": {
            "version": torch.__version__,
            "git_version": torch.version.git_version,
            "cuda_runtime_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
        },
        "transformers": distribution_record("transformers"),
        "tokenizers": distribution_record("tokenizers"),
    },
    "hardware": {
        "cuda_visible_devices": gpu_indices,
        "gpus": [gpu_record(index) for index in gpu_indices],
    },
    "process_environment": {
        "NCCL_NET": env("DIAGVUL_INFER_NCCL_NET"),
        "PYTHONPATH": env("DIAGVUL_INFER_SERVER_ROOT_DIR") + "/src",
    },
    "artifacts": {
        "runtime_config_path": env("DIAGVUL_INFER_LOADED_CONFIG_PATH"),
        "runtime_config_sha256": env("DIAGVUL_INFER_SERVER_CONFIG_SHA256"),
        "task_config_path": env("DIAGVUL_INFER_SERVER_TASK_CONFIG_PATH"),
        "task_config_sha256": env("DIAGVUL_INFER_SERVER_TASK_CONFIG_SHA256"),
        "model_path": env("DIAGVUL_INFER_SERVER_MODEL_PATH"),
        "tokenizer_path": env("DIAGVUL_INFER_SERVER_TOKENIZER_PATH"),
        "model_revision": env("DIAGVUL_INFER_MODEL_REVISION"),
        "tokenizer_revision": env("DIAGVUL_INFER_TOKENIZER_REVISION"),
        "model_manifest_path": env("DIAGVUL_INFER_SERVER_MODEL_MANIFEST_PATH"),
        "model_manifest_sha256": env("DIAGVUL_INFER_MODEL_MANIFEST_SHA256"),
        "server_command_path": env("DIAGVUL_INFER_SERVER_COMMAND_PATH"),
        "server_command_sha256": sha256_path(
            Path(env("DIAGVUL_INFER_SERVER_COMMAND_PATH"))
        ),
        "server_pid_path": env("DIAGVUL_INFER_SERVER_PID_PATH"),
    },
    "serving": {
        "served_model_name": env("DIAGVUL_INFER_SERVED_MODEL_NAME"),
        "base_served_model_name": env("DIAGVUL_INFER_BASE_SERVED_MODEL_NAME"),
        "lora_enabled": env("DIAGVUL_INFER_LORA_ENABLED") == "true",
        "data_parallel_size": int(env("DIAGVUL_INFER_DP_SIZE")),
        "tensor_parallel_size": int(env("DIAGVUL_INFER_TP_SIZE")),
        "api_server_count": int(env("DIAGVUL_INFER_API_SERVER_COUNT")),
        "data_parallel_backend": env("DIAGVUL_INFER_DP_BACKEND"),
        "host": env("DIAGVUL_INFER_HOST"),
        "port": int(env("DIAGVUL_INFER_PORT")),
        "dtype": env("DIAGVUL_INFER_VLLM_DTYPE"),
        "max_model_len": int(env("DIAGVUL_INFER_MAX_MODEL_LEN")),
        "max_num_seqs": int(env("DIAGVUL_INFER_MAX_NUM_SEQS")),
        "max_num_batched_tokens": int(env("DIAGVUL_INFER_MAX_NUM_BATCHED_TOKENS")),
        "gpu_memory_utilization": float(env("DIAGVUL_INFER_GPU_MEMORY_UTILIZATION")),
        "logprobs_mode": env("DIAGVUL_INFER_LOGPROBS_MODE"),
        "prefix_caching": env("DIAGVUL_INFER_ENABLE_PREFIX_CACHING") == "true",
        "mamba_cache_mode": env("DIAGVUL_INFER_MAMBA_CACHE_MODE"),
        "generation_config": env("DIAGVUL_INFER_VLLM_GENERATION_CONFIG"),
        "language_model_only": env("DIAGVUL_INFER_LANGUAGE_MODEL_ONLY") == "true",
        "trust_remote_code": env("DIAGVUL_INFER_TRUST_REMOTE_CODE") == "true",
        "hf_overrides": requested_hf_overrides,
        "effective_hf_overrides": effective_hf_overrides,
        "seed": int(env("DIAGVUL_INFER_SEED")),
        "speculative_decoding": False,
        "mtp": False,
        "automatic_tool_choice": False,
        "reasoning_output": thinking_enabled,
        "chunked_prefill_enabled": True,
        "request_logging_enabled": False,
        "uvicorn_access_logging_enabled": False,
    },
}
if model_class_overrides:
    manifest["serving"]["model_class_overrides"] = model_class_overrides
    manifest["serving"]["model_impl"] = "vllm"
if manifest["serving"]["lora_enabled"]:
    manifest["artifacts"].update(
        {
            "lora_adapter_path": env("DIAGVUL_INFER_SERVER_LORA_ADAPTER_PATH"),
            "lora_adapter_manifest_path": env(
                "DIAGVUL_INFER_SERVER_LORA_ADAPTER_MANIFEST_PATH"
            ),
            "lora_adapter_manifest_sha256": env(
                "DIAGVUL_INFER_LORA_ADAPTER_MANIFEST_SHA256"
            ),
        }
    )
    manifest["serving"].update(
        {
            "lora_adapter_name": env("DIAGVUL_INFER_LORA_ADAPTER_NAME"),
            "lora_max_rank": int(env("DIAGVUL_INFER_LORA_MAX_RANK")),
            "lora_max_adapters": 1,
            "lora_max_cpu_adapters": 1,
            "lora_dtype": env("DIAGVUL_INFER_LORA_DTYPE"),
        }
    )
if requires_tokenizer_eos_identity:
    manifest["artifacts"]["tokenizer_eos_token_id"] = tokenizer_eos_token_id
if structured_outputs_backend is not None:
    manifest["serving"]["structured_outputs_backend"] = structured_outputs_backend
    manifest["software"][structured_outputs_backend] = distribution_record(
        structured_outputs_backend
    )
    if structured_outputs_enable_in_reasoning is not None:
        manifest["serving"]["structured_outputs_enable_in_reasoning"] = (
            structured_outputs_enable_in_reasoning
        )
if thinking_enabled:
    manifest["serving"]["reasoning_parser"] = reasoning_parser
resolved_path = os.environ.get("DIAGVUL_INFER_RESOLVED_CONFIG_PATH", "").strip()
if resolved_path:
    manifest["artifacts"].update(
        {
            "resolved_runtime_path": resolved_path,
            "resolved_runtime_sha256": env("DIAGVUL_INFER_RESOLVED_CONFIG_SHA256"),
            "runtime_protocol_sha256": env("DIAGVUL_INFER_RUNTIME_PROTOCOL_SHA256"),
            "runtime_execution_sha256": env("DIAGVUL_INFER_RUNTIME_EXECUTION_SHA256"),
        }
    )

output_path = Path(env("DIAGVUL_INFER_SERVER_ENVIRONMENT_PATH"))
with tempfile.NamedTemporaryFile(
    "w", encoding="utf-8", dir=output_path.parent, delete=False
) as handle:
    json.dump(manifest, handle, ensure_ascii=False, indent=2, sort_keys=True)
    handle.write("\n")
    handle.flush()
    os.fsync(handle.fileno())
    temporary_path = Path(handle.name)
os.replace(temporary_path, output_path)
PY
}

start_server() {
  MODEL_PATH="$(diagvul_resolve_path "$ROOT_DIR" "$DIAGVUL_INFER_MODEL_PATH")"
  TOKENIZER_PATH="$(diagvul_resolve_path "$ROOT_DIR" "$DIAGVUL_INFER_TOKENIZER_PATH")"
  MODEL_MANIFEST_PATH="$(diagvul_resolve_path "$ROOT_DIR" "$DIAGVUL_INFER_MODEL_MANIFEST_PATH")"
  LORA_ADAPTER_PATH=""
  LORA_ADAPTER_MANIFEST_PATH=""
  [[ -e "$MODEL_PATH" ]] || diagvul_die "model path not found: $MODEL_PATH"
  [[ -e "$TOKENIZER_PATH" ]] || diagvul_die "tokenizer path not found: $TOKENIZER_PATH"
  [[ -f "$MODEL_MANIFEST_PATH" ]] || \
    diagvul_die "model manifest not found: $MODEL_MANIFEST_PATH"
  [[ "$DIAGVUL_INFER_MODEL_MANIFEST_SHA256" =~ ^[0-9a-f]{64}$ ]] || \
    diagvul_die "DIAGVUL_INFER_MODEL_MANIFEST_SHA256 must be 64 lowercase hex characters"
  local actual_model_manifest_sha256
  actual_model_manifest_sha256="$(sha256sum "$MODEL_MANIFEST_PATH" | awk '{print $1}')"
  [[ "$actual_model_manifest_sha256" == "$DIAGVUL_INFER_MODEL_MANIFEST_SHA256" ]] || \
    diagvul_die "model manifest SHA-256 mismatch: expected=$DIAGVUL_INFER_MODEL_MANIFEST_SHA256 actual=$actual_model_manifest_sha256"
  if [[ "$DIAGVUL_INFER_LORA_ENABLED" == "true" ]]; then
    LORA_ADAPTER_PATH="$(diagvul_resolve_path "$ROOT_DIR" "$DIAGVUL_INFER_LORA_ADAPTER_PATH")"
    LORA_ADAPTER_MANIFEST_PATH="$(diagvul_resolve_path "$ROOT_DIR" "$DIAGVUL_INFER_LORA_ADAPTER_MANIFEST_PATH")"
    [[ -d "$LORA_ADAPTER_PATH" ]] || \
      diagvul_die "LoRA adapter directory not found: $LORA_ADAPTER_PATH"
    [[ -f "$LORA_ADAPTER_MANIFEST_PATH" ]] || \
      diagvul_die "LoRA adapter manifest not found: $LORA_ADAPTER_MANIFEST_PATH"
    [[ "$DIAGVUL_INFER_LORA_ADAPTER_MANIFEST_SHA256" =~ ^[0-9a-f]{64}$ ]] || \
      diagvul_die "DIAGVUL_INFER_LORA_ADAPTER_MANIFEST_SHA256 must be lowercase SHA-256"
    local actual_lora_manifest_sha256
    actual_lora_manifest_sha256="$(sha256sum "$LORA_ADAPTER_MANIFEST_PATH" | awk '{print $1}')"
    [[ "$actual_lora_manifest_sha256" == "$DIAGVUL_INFER_LORA_ADAPTER_MANIFEST_SHA256" ]] || \
      diagvul_die "LoRA adapter manifest SHA-256 mismatch"
  fi
  is_running && diagvul_die "server already running with pid $(<"$PID_PATH")"
  [[ ! -e "$PID_PATH" ]] || \
    diagvul_die "stale PID file exists; inspect it first: $PID_PATH"
  if [[ "$ACTION" == "start-resume" ]]; then
    select_resume_artifact_paths
  else
    [[ ! -e "$LOG_PATH" && ! -e "$COMMAND_PATH" && ! -e "$ENVIRONMENT_PATH" ]] || \
      diagvul_die "run log already exists; choose a new RUN_ID: $RUN_LOG_DIR"
  fi
  validate_topology_and_gpus
  if [[ -n "$(ss -H -ltn "sport = :${DIAGVUL_INFER_PORT}")" ]]; then
    diagvul_die "TCP port ${DIAGVUL_INFER_PORT} is already listening; refusing to start"
  fi
  activate_and_validate_server_env
  if [[ "$DIAGVUL_INFER_LORA_ENABLED" == "true" ]]; then
    PYTHONPATH="${ROOT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}" \
      python -m diagvul.modeling.infer.lora validate \
        --adapter-dir "$LORA_ADAPTER_PATH" \
        --manifest "$LORA_ADAPTER_MANIFEST_PATH" \
        --manifest-sha256 "$DIAGVUL_INFER_LORA_ADAPTER_MANIFEST_SHA256" \
        --base-index "$MODEL_PATH/model.safetensors.index.json"
  fi
  validate_hf_overrides_json
  validate_model_class_overrides_json
  diagvul_raise_nofile_limit
  mkdir -p "$(dirname "$LOG_PATH")" "$RUN_TMP_DIR"

  local vllm_bin config_sha256 task_config_path lora_modules_json
  local structured_outputs_config_json=""
  vllm_bin="$(command -v vllm)"
  config_sha256="$(sha256sum "$DIAGVUL_INFER_LOADED_CONFIG_PATH" | awk '{print $1}')"
  task_config_path="$(diagvul_resolve_path "$ROOT_DIR" "$DIAGVUL_INFER_TASK_CONFIG_PATH")"
  resolve_strategy_server_requirements "$task_config_path"
  structured_outputs_config_json="$DIAGVUL_INFER_SERVER_STRUCTURED_OUTPUTS_CONFIG_JSON"
  local -a command=(
    "$vllm_bin" serve "$MODEL_PATH"
    --tokenizer "$TOKENIZER_PATH"
    --served-model-name "$DIAGVUL_INFER_BASE_SERVED_MODEL_NAME"
    --host "$DIAGVUL_INFER_HOST"
    --port "$DIAGVUL_INFER_PORT"
    --dtype "$DIAGVUL_INFER_VLLM_DTYPE"
    --data-parallel-size "$DIAGVUL_INFER_DP_SIZE"
    --tensor-parallel-size "$DIAGVUL_INFER_TP_SIZE"
    --data-parallel-backend "$DIAGVUL_INFER_DP_BACKEND"
    --api-server-count "$DIAGVUL_INFER_API_SERVER_COUNT"
    --max-model-len "$DIAGVUL_INFER_MAX_MODEL_LEN"
    --max-num-seqs "$DIAGVUL_INFER_MAX_NUM_SEQS"
    --max-num-batched-tokens "$DIAGVUL_INFER_MAX_NUM_BATCHED_TOKENS"
    --gpu-memory-utilization "$DIAGVUL_INFER_GPU_MEMORY_UTILIZATION"
    --logprobs-mode "$DIAGVUL_INFER_LOGPROBS_MODE"
    --mamba-cache-mode "$DIAGVUL_INFER_MAMBA_CACHE_MODE"
    --generation-config "$DIAGVUL_INFER_VLLM_GENERATION_CONFIG"
    --hf-overrides "$DIAGVUL_INFER_HF_OVERRIDES_JSON"
    --language-model-only
    --enable-chunked-prefill
    --no-enable-auto-tool-choice
    --no-enable-log-requests
    --disable-uvicorn-access-log
    --seed "$DIAGVUL_INFER_SEED"
  )
  if [[ "$DIAGVUL_INFER_MODEL_CLASS_OVERRIDES_JSON" != "{}" ]]; then
    command+=(
      --model-impl vllm
      --model-class-overrides "$DIAGVUL_INFER_MODEL_CLASS_OVERRIDES_JSON"
    )
  fi
  if [[ "$DIAGVUL_INFER_LORA_ENABLED" == "true" ]]; then
    lora_modules_json="$(
      DIAGVUL_INFER_JSON_LORA_NAME="$DIAGVUL_INFER_LORA_ADAPTER_NAME" \
      DIAGVUL_INFER_JSON_LORA_PATH="$LORA_ADAPTER_PATH" \
      DIAGVUL_INFER_JSON_BASE_NAME="$DIAGVUL_INFER_BASE_SERVED_MODEL_NAME" \
      python -c 'import json,os; print(json.dumps({"base_model_name":os.environ["DIAGVUL_INFER_JSON_BASE_NAME"],"name":os.environ["DIAGVUL_INFER_JSON_LORA_NAME"],"path":os.environ["DIAGVUL_INFER_JSON_LORA_PATH"]},sort_keys=True,separators=(",",":")))'
    )"
    command+=(
      --enable-lora
      --lora-modules "$lora_modules_json"
      --max-lora-rank "$DIAGVUL_INFER_LORA_MAX_RANK"
      --max-loras 1
      --max-cpu-loras 1
      --lora-dtype "$DIAGVUL_INFER_LORA_DTYPE"
    )
  fi
  if [[ -n "$structured_outputs_config_json" ]]; then
    command+=(
      --structured-outputs-config "$structured_outputs_config_json"
    )
  fi
  if [[ -n "$DIAGVUL_INFER_REASONING_PARSER" ]]; then
    command+=(--reasoning-parser "$DIAGVUL_INFER_REASONING_PARSER")
  fi
  if [[ "$DIAGVUL_INFER_ENABLE_PREFIX_CACHING" == "true" ]]; then
    command+=(--enable-prefix-caching)
  else
    command+=(--no-enable-prefix-caching)
  fi
  if [[ "$DIAGVUL_INFER_TRUST_REMOTE_CODE" == "true" ]]; then
    command+=(--trust-remote-code)
  fi
  {
    printf '# config=%q\n' "$DIAGVUL_INFER_LOADED_CONFIG_PATH"
    printf '# config_sha256=%s\n' "$config_sha256"
    if [[ -n "${DIAGVUL_INFER_RESOLVED_CONFIG_PATH:-}" ]]; then
      printf '# resolved_config=%q\n' "$DIAGVUL_INFER_RESOLVED_CONFIG_PATH"
      printf '# resolved_config_sha256=%s\n' "$DIAGVUL_INFER_RESOLVED_CONFIG_SHA256"
      printf '# protocol_sha256=%s\n' "$DIAGVUL_INFER_RUNTIME_PROTOCOL_SHA256"
      printf '# execution_sha256=%s\n' "$DIAGVUL_INFER_RUNTIME_EXECUTION_SHA256"
    fi
    printf '%q ' env "CUDA_VISIBLE_DEVICES=$DIAGVUL_INFER_CUDA_DEVICES" \
      "NCCL_NET=$DIAGVUL_INFER_NCCL_NET" "PYTHONPATH=${ROOT_DIR}/src" \
      "${command[@]}"
    printf '\n'
  } > "$COMMAND_PATH"
  write_environment_manifest "$ENVIRONMENT_PATH" "$config_sha256"
  update_current_environment_link
  NCCL_NET="$DIAGVUL_INFER_NCCL_NET" \
    setsid env "CUDA_VISIBLE_DEVICES=$DIAGVUL_INFER_CUDA_DEVICES" \
    "NCCL_NET=$DIAGVUL_INFER_NCCL_NET" \
    "PYTHONPATH=${ROOT_DIR}/src" \
    "${command[@]}" >"$LOG_PATH" 2>&1 < /dev/null &
  local pid=$!
  echo "$pid" > "$PID_PATH"
  # The background PID can briefly still be `setsid` before it execs vLLM.
  # Wait for that transition so validation does not inspect the launcher env.
  wait_for_live_process_environment "$pid" "$structured_outputs_config_json"
  echo "started pid=$pid log=$LOG_PATH"

  local _
  for _ in $(seq 1 "$DIAGVUL_INFER_READY_TIMEOUT_SECONDS"); do
    if ! kill -0 "$pid" 2>/dev/null; then
      tail -n 120 "$LOG_PATH" >&2 || true
      diagvul_die "vLLM exited before becoming ready"
    fi
    if curl --fail --silent --max-time 2 \
      "http://${DIAGVUL_INFER_HOST}:${DIAGVUL_INFER_PORT}/health" >/dev/null; then
      validate_live_process_environment "$pid" "$structured_outputs_config_json"
      echo "validated live process environment NCCL_NET=$DIAGVUL_INFER_NCCL_NET"
      echo "ready endpoint=http://${DIAGVUL_INFER_HOST}:${DIAGVUL_INFER_PORT}"
      return
    fi
    sleep 1
  done
  diagvul_die "vLLM did not become ready within ${DIAGVUL_INFER_READY_TIMEOUT_SECONDS}s"
}

stop_server() {
  is_running || diagvul_die "no running server recorded at $PID_PATH"
  local pid owner command sid
  pid="$(<"$PID_PATH")"
  owner="$(ps -o user= -p "$pid" | xargs)"
  command="$(ps -o args= -p "$pid")"
  sid="$(ps -o sid= -p "$pid" | tr -d ' ')"
  [[ "$owner" == "$(id -un)" ]] || diagvul_die "pid $pid belongs to $owner"
  [[ "$command" == *"vllm serve"* ]] || \
    diagvul_die "pid $pid is not a vllm serve command"
  [[ "$sid" == "$pid" ]] || diagvul_die "pid $pid is not its own session leader"
  kill -TERM -- "-$pid"
  local _
  for _ in $(seq 1 "$DIAGVUL_INFER_STOP_TIMEOUT_SECONDS"); do
    if ! kill -0 "$pid" 2>/dev/null; then
      rm -f "$PID_PATH"
      echo "stopped pid=$pid"
      return
    fi
    sleep 1
  done
  diagvul_die \
    "server pid $pid did not exit after ${DIAGVUL_INFER_STOP_TIMEOUT_SECONDS}s; inspect it manually"
}

status_server() {
  if is_running; then
    local pid
    pid="$(<"$PID_PATH")"
    echo "running pid=$pid"
    ps -o pid,ppid,sid,etime,args -p "$pid"
  else
    echo "not running for run_id=$RUN_ID"
    return 1
  fi
}

case "$ACTION" in
  start|start-resume) start_server ;;
  stop) stop_server ;;
  status) status_server ;;
esac
