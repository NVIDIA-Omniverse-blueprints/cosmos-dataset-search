#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
environment_args=(--project-directory "$SCRIPT_DIR")
cli_profiles=""
option_next=""
for argument in "$@"; do
  if [[ -n "$option_next" ]]; then
    if [[ "$option_next" == --profile ]]; then
      cli_profiles+=",$argument"
    else
      environment_args+=("$option_next" "$argument")
    fi
    option_next=""
  else
    case "$argument" in
      --env-file|--project-directory|--profile) option_next="$argument" ;;
      --env-file=*|--project-directory=*) environment_args+=("$argument") ;;
      --profile=*) cli_profiles+=",${argument#--profile=}" ;;
      --) break ;;
    esac
  fi
done
if [[ -n "$option_next" ]]; then
  echo "$option_next requires a value." >&2
  exit 2
fi

# Let Compose resolve .env, COMPOSE_ENV_FILES and CLI env files in its own
# precedence order. An empty model avoids requiring unrelated deployment values.
# Filter before capture: never print or retain the rest of the environment.
declare -A selected=()
selection="$(docker compose "${environment_args[@]}" -f - \
  config --environment <<< 'services: {}' \
  | sed -n -E '/^(VECTOR_DB_BACKEND|COMPOSE_PROFILES|CAPTION_EMBED_PROVIDER|CVDS_REMOTE_CR2|CVDS_GPU_PLACEMENT|COSMOS_EMBED_GPUS|CRADIO_V4_NIM_GPUS|COSMOS_REASON_GPUS|CAPTION_EMBED_NIM_GPUS|COSMOS_EMBED_GPU_IDS?|CRADIO_GPU_IDS?|COSMOS_REASON_GPU_IDS?|CAPTION_EMBED_GPU_IDS?|MILVUS_GPU_ID)=/p')"
while IFS='=' read -r name value; do
  [[ -z "$name" ]] || selected["$name"]="$value"
done <<< "$selection"
backend="${selected[VECTOR_DB_BACKEND]:-}"
profiles="${selected[COMPOSE_PROFILES]:-}$cli_profiles"
remote_reasoner="${selected[CVDS_REMOTE_CR2]:-false}"
caption_provider="${selected[CAPTION_EMBED_PROVIDER]:-nemotron3}"
backend="${backend:-milvus}"
case "$backend" in
  milvus|lancedb) ;;
  *) echo "VECTOR_DB_BACKEND must be milvus or lancedb." >&2; exit 2 ;;
esac
export VECTOR_DB_BACKEND="$backend"
compose_args=(--project-directory "$SCRIPT_DIR" -f "$SCRIPT_DIR/docker-compose.build.yml")
caption_provider="${caption_provider:-nemotron3}"
case "$caption_provider" in
  nemotron3) ;;
  qwen3) compose_args+=(-f "$SCRIPT_DIR/docker-compose.qwen3.yml") ;;
  *) echo "CAPTION_EMBED_PROVIDER must be nemotron3 or qwen3." >&2; exit 2 ;;
esac
export CAPTION_EMBED_PROVIDER="$caption_provider"
if [[ "$remote_reasoner" == "true" ]]; then
  compose_args+=(-f "$SCRIPT_DIR/remote-cr2-override.yml")
fi
if [[ "$backend" == "lancedb" ]]; then
  case ",$profiles," in
    *,milvus-only,*|*,\*,*)
      echo "The milvus-only profile cannot be enabled in a LanceDB deployment." >&2
      exit 2 ;;
  esac
  compose_args+=(-f "$SCRIPT_DIR/lancedb-compose.yml")
fi
# Count reservations all select the first host GPU. Assign nonoverlapping
# device IDs by default; operators can opt into the legacy count behavior.
placement="${selected[CVDS_GPU_PLACEMENT]:-auto}"
case "$placement" in
  count) exec docker compose "${compose_args[@]}" "$@" ;;
  auto) ;;
  *) echo "CVDS_GPU_PLACEMENT must be auto or count." >&2; exit 2 ;;
esac

services=(cosmos-embed cradio-v4-nim cosmos-reason caption-embedding-nim)
count_names=(COSMOS_EMBED_GPUS CRADIO_V4_NIM_GPUS COSMOS_REASON_GPUS CAPTION_EMBED_NIM_GPUS)
id_names=(COSMOS_EMBED_GPU_ID CRADIO_GPU_ID COSMOS_REASON_GPU_ID CAPTION_EMBED_GPU_ID)
# Assign every configured model a stable slot, including the profile-disabled
# reasoner. Selecting a service/profile on a later command must not move a GPU
# used by a running service that Compose was not asked to recreate.
declare -A counts=() assignments=() reserved=()
has_uuid=false
fail() { echo "$*" >&2; exit 2; }
validate_id() {
  [[ "$1" =~ ^(0|[1-9][0-9]*|GPU-[A-Za-z0-9-]+|MIG-[A-Za-z0-9/-]+)$ ]] || fail "Invalid GPU device ID in $2."
}
# Reserve all explicit IDs first so a later override cannot collide with an
# earlier automatic assignment. Matching counts also keep vLLM TP consistent.
for index in "${!services[@]}"; do
  service="${services[$index]}"
  count="${selected[${count_names[$index]}]:-1}"
  [[ "$count" =~ ^(0|[1-9][0-9]*)$ && ${#count} -le 2 ]] || fail "${count_names[$index]} must be an integer from 0 to 64 in auto placement."
  (( count <= 64 )) || fail "${count_names[$index]} must be at most 64."
  counts["$service"]="$count"
  name="${id_names[$index]}"
  ids="${selected[${name}S]:-${selected[$name]:-}}"
  [[ -n "$ids" ]] || continue
  [[ "$ids" != ,* && "$ids" != *, && "$ids" != *,,* ]] || fail "Empty GPU device ID in ${name}S."
  IFS=',' read -r -a devices <<< "$ids"
  (( ${#devices[@]} == count )) || fail "${name}S must contain $count IDs to match ${count_names[$index]}."
  for device in "${devices[@]}"; do
    validate_id "$device" "${name}S"
    [[ -z "${reserved[$device]:-}" ]] || fail "GPU $device is assigned to more than one model service. Use count mode or a deliberate custom overlay for sharing."
    reserved["$device"]="$service"
    [[ "$device" =~ ^[0-9]+$ ]] || has_uuid=true
  done
  assignments["$service"]="$ids"
done

# A UUID cannot be compared with a host index without querying the target host.
# Require explicit UUIDs for every configured model instead of guessing aliases.
if [[ "$has_uuid" == true ]]; then
  for service in "${services[@]}"; do
    [[ -n "${counts[$service]:-}" && "${counts[$service]}" != 0 ]] || continue
    [[ -n "${assignments[$service]:-}" ]] || fail "Set every configured model's GPU_IDS when using UUIDs; automatic numeric IDs could alias them."
    IFS=',' read -r -a devices <<< "${assignments[$service]}"
    for device in "${devices[@]}"; do
      [[ ! "$device" =~ ^[0-9]+$ ]] || fail "Use UUIDs consistently for all model GPU_IDS; numeric IDs could alias them."
    done
  done
fi

next_device=0
for service in "${services[@]}"; do
  [[ -n "${counts[$service]:-}" && -z "${assignments[$service]:-}" ]] || continue
  devices=()
  for ((slot=0; slot<counts[$service]; slot++)); do
    while [[ -n "${reserved[$next_device]:-}" ]]; do next_device=$((next_device + 1)); done
    devices+=("$next_device")
    reserved["$next_device"]="$service"
    next_device=$((next_device + 1))
  done
  assignments["$service"]="$(IFS=','; echo "${devices[*]}")"
done

# Keep only nonsensitive device reservations in this temporary overlay. It is
# removed on success, failure or interruption; no project .env file is changed.
gpu_overlay="$(mktemp "${TMPDIR:-/tmp}/cvds-gpu-placement.XXXXXX.yml")"
trap 'rm -f "$gpu_overlay"' EXIT
write_devices() {
  local service="$1" ids="$2" device
  local -a devices=()
  printf '  %s:\n    deploy:\n      resources:\n        reservations:\n' "$service"
  if [[ -z "$ids" ]]; then
    printf '          devices: !override []\n'
    return
  fi
  printf '          devices: !override\n            - driver: nvidia\n              capabilities: [gpu]\n              device_ids:\n'
  IFS=',' read -r -a devices <<< "$ids"
  for device in "${devices[@]}"; do printf '                - "%s"\n' "$device"; done
}
{
  echo 'services:'
  for service in "${services[@]}"; do
    [[ -n "${counts[$service]:-}" ]] || continue
    write_devices "$service" "${assignments[$service]:-}"
  done
  if [[ "$backend" == milvus ]]; then
    milvus_device="${selected[MILVUS_GPU_ID]:-${assignments[cosmos-embed]%%,*}}"
    milvus_device="${milvus_device:-0}"
    validate_id "$milvus_device" MILVUS_GPU_ID
    write_devices milvus "$milvus_device"
    printf '    environment:\n      CUDA_VISIBLE_DEVICES: "0"\n'
  fi
} > "$gpu_overlay"
docker compose "${compose_args[@]}" -f "$gpu_overlay" "$@"
