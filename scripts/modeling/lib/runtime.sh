#!/usr/bin/env bash

diagvul_die() {
  echo "ERROR: $*" >&2
  exit 1
}

diagvul_resolve_path() {
  local project_root="$1"
  local value="$2"
  if [[ "$value" == /* ]]; then
    realpath -m "$value"
  else
    realpath -m "${project_root}/${value}"
  fi
}

diagvul_validate_run_id() {
  local run_id="$1"
  [[ "$run_id" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || \
    diagvul_die "invalid RUN_ID: $run_id"
}

diagvul_require_project_path() {
  local project_root="$1"
  local path="$2"
  [[ "$path" == "${project_root}/"* ]] || \
    diagvul_die "configured path must stay inside project root: $path"
}

diagvul_read_toml_bootstrap_string() {
  local path="$1"
  local requested_section="$2"
  local requested_key="$3"

  awk -v requested_section="$requested_section" -v requested_key="$requested_key" '
    BEGIN {
      current_section = ""
      found = 0
      invalid = 0
    }
    /^[[:space:]]*($|#)/ { next }
    /^[[:space:]]*\[[A-Za-z0-9_.-]+\][[:space:]]*$/ {
      current_section = $0
      sub(/^[[:space:]]*\[/, "", current_section)
      sub(/\][[:space:]]*$/, "", current_section)
      next
    }
    {
      line = $0
      if (current_section != requested_section ||
          line !~ "^[[:space:]]*" requested_key "[[:space:]]*=") {
        next
      }
      sub("^[[:space:]]*" requested_key "[[:space:]]*=[[:space:]]*", "", line)
      sub(/[[:space:]]*$/, "", line)
      if (line !~ /^"[^"]*"$/) {
        invalid = 1
        next
      }
      value = substr(line, 2, length(line) - 2)
      if (value == "" || index(value, "\\") != 0) {
        invalid = 1
        next
      }
      found += 1
      result = value
    }
    END {
      if (invalid || found != 1) {
        exit 1
      }
      print result
    }
  ' "$path"
}

diagvul_load_config() {
  local project_root="$1"
  local requested_path="$2"
  local run_id="${3:-}"
  local resolved_path variable_name variable_value
  local requested_host_config requested_allocation_config
  local host_config allocation_config conda_script environment_dump resolved_output
  local schema_version client_conda_env

  [[ -n "$requested_path" ]] || diagvul_die "CONFIG_PATH is required"
  resolved_path="$(diagvul_resolve_path "$project_root" "$requested_path")"
  diagvul_require_project_path "$project_root" "$resolved_path"
  [[ -f "$resolved_path" ]] || diagvul_die "config file not found: $resolved_path"
  [[ "$resolved_path" == *.toml ]] || \
    diagvul_die "CONFIG_PATH must be a layered TOML run spec: $resolved_path"
  [[ -n "$run_id" ]] || diagvul_die "RUN_ID is required for a layered TOML config"

  requested_host_config="${DIAGVUL_INFER_LOCAL_HOST_CONFIG:-configs/modeling/local/host.env}"
  requested_allocation_config="${DIAGVUL_INFER_LOCAL_ALLOCATION_CONFIG:-configs/modeling/local/allocation.env}"

  while IFS= read -r variable_name; do
    unset "$variable_name"
  done < <(compgen -A variable DIAGVUL_INFER_ || true)

  if ! schema_version="$(
    diagvul_read_toml_bootstrap_string "$resolved_path" "" schema_version
  )"; then
    diagvul_die "runtime config schema_version must be one plain TOML string"
  fi

  if [[ "$schema_version" == "diagvul.inference-run.v2" ]]; then
    if ! conda_script="$(
      diagvul_read_toml_bootstrap_string "$resolved_path" paths conda_sh
    )"; then
      diagvul_die "paths.conda_sh must be one plain TOML string"
    fi
    if ! client_conda_env="$(
      diagvul_read_toml_bootstrap_string \
        "$resolved_path" software client_conda_env
    )"; then
      diagvul_die "software.client_conda_env must be one plain TOML string"
    fi
    [[ "$conda_script" == /* && -f "$conda_script" ]] || \
      diagvul_die "paths.conda_sh must be an existing absolute file"
    # shellcheck disable=SC1090
    source "$conda_script"
    conda activate "$client_conda_env"

    resolved_output="${project_root}/tmp/infer/resolved/${run_id}.resolved.toml"
    mkdir -p "$(dirname "$resolved_output")"
    environment_dump="$(mktemp "${TMPDIR:-/tmp}/diagvul-runtime.XXXXXX")"
    if ! PYTHONPATH="${project_root}/src${PYTHONPATH:+:${PYTHONPATH}}" \
      python -m diagvul.modeling.infer.runtime_spec \
        --project-root "$project_root" \
        --run-spec "$resolved_path" \
        --run-id "$run_id" \
        --output "$resolved_output" \
        --format env0 >"$environment_dump"; then
      rm -f "$environment_dump"
      diagvul_die "failed to resolve inference-run.v2 configuration"
    fi
    while IFS= read -r -d '' variable_name && IFS= read -r -d '' variable_value; do
      printf -v "$variable_name" '%s' "$variable_value"
      export "$variable_name"
    done <"$environment_dump"
    rm -f "$environment_dump"
    DIAGVUL_INFER_LOADED_CONFIG_PATH="$resolved_path"
    export DIAGVUL_INFER_LOADED_CONFIG_PATH
    return
  fi
  [[ "$schema_version" == "diagvul.inference-run.v1" ]] || \
    diagvul_die "unsupported runtime config schema: $schema_version"

  host_config="$(diagvul_resolve_path "$project_root" "$requested_host_config")"
  allocation_config="$(diagvul_resolve_path "$project_root" "$requested_allocation_config")"
  [[ -f "$host_config" ]] || diagvul_die \
    "host config not found: $host_config (copy configs/modeling/local/host.env.example)"
  [[ -f "$allocation_config" ]] || diagvul_die \
    "allocation config not found: $allocation_config (copy configs/modeling/local/allocation.env.example)"

  diagvul_load_bootstrap_host_config "$host_config"
  conda_script="$DIAGVUL_INFER_CONDA_SH"
  [[ "$conda_script" == /* && -f "$conda_script" ]] || \
    diagvul_die "DIAGVUL_INFER_CONDA_SH must be an existing absolute file"
  # shellcheck disable=SC1090
  source "$conda_script"
  conda activate "$DIAGVUL_INFER_CLIENT_CONDA_ENV"

  resolved_output="${project_root}/tmp/infer/resolved/${run_id}.runtime.resolved.json"
  mkdir -p "$(dirname "$resolved_output")"
  environment_dump="$(mktemp "${TMPDIR:-/tmp}/diagvul-runtime.XXXXXX")"
  if ! PYTHONPATH="${project_root}/src${PYTHONPATH:+:${PYTHONPATH}}" \
    python -m diagvul.modeling.infer.runtime_spec \
      --project-root "$project_root" \
      --run-spec "$resolved_path" \
      --host-config "$host_config" \
      --allocation-config "$allocation_config" \
      --run-id "$run_id" \
      --output "$resolved_output" \
      --format env0 >"$environment_dump"; then
    rm -f "$environment_dump"
    diagvul_die "failed to resolve layered runtime configuration"
  fi
  while IFS= read -r -d '' variable_name && IFS= read -r -d '' variable_value; do
    printf -v "$variable_name" '%s' "$variable_value"
    export "$variable_name"
  done <"$environment_dump"
  rm -f "$environment_dump"
  DIAGVUL_INFER_LOCAL_HOST_CONFIG="$host_config"
  DIAGVUL_INFER_LOCAL_ALLOCATION_CONFIG="$allocation_config"
  export DIAGVUL_INFER_LOCAL_HOST_CONFIG DIAGVUL_INFER_LOCAL_ALLOCATION_CONFIG
  DIAGVUL_INFER_LOADED_CONFIG_PATH="$resolved_path"
  export DIAGVUL_INFER_LOADED_CONFIG_PATH
}

diagvul_load_bootstrap_host_config() {
  local path="$1"
  local line key value line_number=0
  local -A allowed=(
    [DIAGVUL_INFER_CONDA_SH]=1
    [DIAGVUL_INFER_VLLM_CONDA_ENV]=1
    [DIAGVUL_INFER_CLIENT_CONDA_ENV]=1
    [DIAGVUL_INFER_LOCAL_MODEL_ROOT]=1
    [DIAGVUL_INFER_LOCAL_DATA_ROOT]=1
    [DIAGVUL_INFER_EXPECTED_VLLM_VERSION]=1
    [DIAGVUL_INFER_EXPECTED_TORCH_CUDA]=1
    [DIAGVUL_INFER_NCCL_NET]=1
    [DIAGVUL_INFER_NOFILE_LIMIT]=1
    [DIAGVUL_INFER_BUSY_GPU_LIMIT_MIB]=1
    [DIAGVUL_INFER_READY_TIMEOUT_SECONDS]=1
    [DIAGVUL_INFER_STOP_TIMEOUT_SECONDS]=1
  )
  local -A seen=()

  while IFS= read -r line || [[ -n "$line" ]]; do
    ((line_number += 1))
    [[ -z "$line" || "$line" =~ ^[[:space:]]*# ]] && continue
    [[ "$line" =~ ^([A-Z][A-Z0-9_]*)=([^[:space:]]+)$ ]] || \
      diagvul_die "$path:$line_number must be an unquoted KEY=value assignment"
    key="${BASH_REMATCH[1]}"
    value="${BASH_REMATCH[2]}"
    [[ -n "${allowed[$key]:-}" ]] || diagvul_die "$path contains unknown key: $key"
    [[ -z "${seen[$key]:-}" ]] || diagvul_die "$path repeats key: $key"
    seen[$key]=1
    printf -v "$key" '%s' "$value"
    export "$key"
  done <"$path"
  for key in "${!allowed[@]}"; do
    [[ -n "${seen[$key]:-}" ]] || diagvul_die "$path is missing key: $key"
  done
}

diagvul_require_var() {
  local name="$1"
  [[ -n "${!name:-}" ]] || \
    diagvul_die "$name is required in $DIAGVUL_INFER_LOADED_CONFIG_PATH"
}

diagvul_require_bool() {
  local name="$1"
  diagvul_require_var "$name"
  [[ "${!name}" =~ ^(true|false)$ ]] || \
    diagvul_die "$name must be true or false"
}

diagvul_require_non_negative_int() {
  local name="$1"
  diagvul_require_var "$name"
  [[ "${!name}" =~ ^[0-9]+$ ]] || \
    diagvul_die "$name must be a non-negative integer"
}

diagvul_require_positive_int() {
  local name="$1"
  diagvul_require_var "$name"
  [[ "${!name}" =~ ^[1-9][0-9]*$ ]] || \
    diagvul_die "$name must be a positive integer"
}

diagvul_require_positive_fraction() {
  local name="$1"
  diagvul_require_var "$name"
  [[ "${!name}" =~ ^(0\.[0-9]*[1-9][0-9]*|1(\.0+)?)$ ]] || \
    diagvul_die "$name must be numeric in (0, 1]"
}

diagvul_activate_conda() {
  local project_root="$1"
  local environment_name="$2"
  local conda_script

  diagvul_require_var DIAGVUL_INFER_CONDA_SH
  conda_script="$(diagvul_resolve_path "$project_root" "$DIAGVUL_INFER_CONDA_SH")"
  [[ -f "$conda_script" ]] || diagvul_die "conda init script not found: $conda_script"
  # shellcheck disable=SC1090
  source "$conda_script"
  conda activate "$environment_name"
}

diagvul_raise_nofile_limit() {
  diagvul_require_positive_int DIAGVUL_INFER_NOFILE_LIMIT
  if (( $(ulimit -Sn) < DIAGVUL_INFER_NOFILE_LIMIT )); then
    ulimit -Sn "$DIAGVUL_INFER_NOFILE_LIMIT" || \
      diagvul_die "cannot raise open-file limit to $DIAGVUL_INFER_NOFILE_LIMIT"
  fi
}
