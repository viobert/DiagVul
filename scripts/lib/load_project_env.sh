#!/usr/bin/env bash

load_diagvul_project_env() {
  local root_dir="$1"
  local env_file="${DIAGVUL_ENV_FILE:-${root_dir}/env/.env}"
  if [[ ! -f "$env_file" ]]; then
    return 0
  fi

  local mode
  mode="$(stat -c '%a' "$env_file" 2>/dev/null || stat -f '%Lp' "$env_file")"
  if [[ "$mode" != "600" ]]; then
    echo "Environment file must be mode 0600: $env_file (mode $mode)" >&2
    return 1
  fi

  set -a
  # shellcheck disable=SC1090
  source "$env_file"
  set +a
}
