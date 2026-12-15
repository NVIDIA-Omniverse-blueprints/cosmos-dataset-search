#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -euo pipefail

LOG_PREFIX="[validate-env]"
ROOT_DIR="$(dirname "${BASH_SOURCE[0]}")/.."
ENV_FILE="${ROOT_DIR}/.env"
ENV_TEMPLATE="${ROOT_DIR}/.env.example"

log_info() {
  local message="$1"
  printf '%s[INFO] %s\n' "$LOG_PREFIX" "$message"
}

log_warn() {
  local message="$1"
  printf '%s[WARN] %s\n' "$LOG_PREFIX" "$message"
}

log_error() {
  local message="$1"
  printf '%s[ERROR] %s\n' "$LOG_PREFIX" "$message" >&2
}

fail() {
  local message="$1"
  log_error "$message"
  exit 1
}

check_required() {
  local var_name="$1"
  local value
  value=${!var_name-}

  if [[ -z "${value:-}" ]]; then
    fail "${var_name} is not set. Populate it in your .env file before continuing."
  fi
}

check_not_placeholder() {
  local var_name="$1"
  local placeholder="$2"
  local value
  value=${!var_name-}

  if [[ "$value" == "$placeholder" ]]; then
    fail "${var_name} is still set to the placeholder value (${placeholder}). Update it in your .env file."
  fi
}

check_directory_exists() {
  local var_name="$1"
  local value
  value=${!var_name-}

  if [[ ! -d "$value" ]]; then
    fail "${var_name} points to '${value}', but that directory does not exist. Create it or update the value."
  fi

  if [[ ! -r "$value" ]]; then
    fail "${var_name} points to '${value}', but it is not readable. Fix the permissions."
  fi

  if [[ ! -w "$value" ]]; then
    log_warn "${var_name} points to '${value}', but it is not writable."
  fi
}

check_integer() {
  local var_name="$1"
  local min_value="$2"
  local value
  value=${!var_name-}

  if ! [[ "$value" =~ ^[0-9]+$ ]]; then
    fail "${var_name} must be an integer. Current value: '${value}'."
  fi

  if (( value < min_value )); then
    fail "${var_name} must be greater than or equal to ${min_value}. Current value: ${value}."
  fi
}

check_boolean() {
  local var_name="$1"
  local value
  value=${!var_name-}

  if [[ "$value" != "true" && "$value" != "false" ]]; then
    fail "${var_name} must be true or false. Current value: '${value}'."
  fi
}

check_log_level() {
  local var_name="$1"
  local allowed_values="$2"
  local value
  value=${!var_name-}

  if [[ -n "$value" ]]; then
    local match=false
    local level
    for level in $allowed_values; do
      if [[ "$value" == "$level" ]]; then
        match=true
        break
      fi
    done

    if [[ "$match" == false ]]; then
      fail "${var_name} must be one of ${allowed_values}. Current value: '${value}'."
    fi
  fi
}

check_cuda_devices() {
  local var_name="$1"
  local value
  value=${!var_name-}

  if [[ -z "$value" ]]; then
    fail "${var_name} is empty. Set it to the GPU device IDs that Milvus can use (e.g., 0 or 0,1)."
  fi

  if ! [[ "$value" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    fail "${var_name} must be a comma-separated list of GPU indices (e.g., '0' or '0,1'). Current value: '${value}'."
  fi
}

check_uri() {
  local var_name="$1"
  local value
  value=${!var_name-}

  if ! [[ "$value" =~ ^https?:// ]]; then
    fail "${var_name} must start with http:// or https://. Current value: '${value}'."
  fi
}

check_path() {
  local var_name="$1"
  local value
  value=${!var_name-}

  if ! [[ "$value" =~ ^/ ]]; then
    fail "${var_name} must start with '/'. Current value: '${value}'."
  fi
}

check_readable_directory() {
  local setting_name="$1"
  local value="$2"

  if [[ ! -d "$value" ]]; then
    fail "${setting_name} points to '${value}', but that directory does not exist. Create it or update the value."
  fi

  if [[ ! -r "$value" || ! -x "$value" ]]; then
    fail "${setting_name} points to '${value}', but it is not readable and traversable. Run 'chmod -R a+rX ${value}' or update the value."
  fi
}

ce1_model_download_command() {
  printf "make download-ce1-model"
}

verify_cosmos_embed_model() {
  local checker="${COSMOS_EMBED_MODEL_INTEGRITY_CHECKER:-${ROOT_DIR}/../../src/cosmos_embed_oss/model_integrity.py}"
  python3 "$checker" --model-id "$COSMOS_EMBED_HF_MODEL_ID" \
    --revision "$COSMOS_EMBED_HF_REVISION" "$@"
}

check_cosmos_embed_model_files() {
  if ! verify_cosmos_embed_model "$1"; then
    fail "CE1 OSS model snapshot failed integrity verification. Repair it with: $(ce1_model_download_command)"
  fi
}

check_cosmos_embed_backend() {
  local value="${COSMOS_EMBED_BACKEND,,}"

  case "$value" in
    ce1-pytorch|pytorch|pytorch-ce1)
      return
      ;;
    *)
      fail "COSMOS_EMBED_BACKEND must select the PyTorch backend. Current value: '${COSMOS_EMBED_BACKEND}'."
      ;;
  esac
}

hf_model_cache_exists() {
  local model_id="$1"
  local revision="$2"
  local cache_name="models--${model_id//\//--}"
  local hf_home="${HF_HOME:-$HOME/.cache/huggingface}"
  hf_home="${hf_home%/}"
  local root="${HF_HUB_CACHE:-${HUGGINGFACE_HUB_CACHE:-${hf_home}/hub}}"

  # Compose mounts the service's HF_HOME volume at a different validator path.
  # Follow the selected hub directory within that volume, including custom
  # subdirectories. External hub paths require the operator's additional mount.
  if [[ -n "${COSMOS_EMBED_HF_CACHE_VALIDATION_PATH:-}" && \
    ( "$root" == "$hf_home" || "$root" == "$hf_home/"* ) ]]; then
    root="${COSMOS_EMBED_HF_CACHE_VALIDATION_PATH}${root#"$hf_home"}"
  fi

  if [[ -d "$root/$cache_name/snapshots/$revision" ]] && \
    verify_cosmos_embed_model "$root/$cache_name/snapshots/$revision"; then
    return 0
  fi

  return 1
}

check_cosmos_embed_oss_config() {
  check_cosmos_embed_backend
  check_boolean COSMOS_EMBED_ALLOW_HF_DOWNLOAD
  check_required COSMOS_EMBED_HF_REVISION
  if ! verify_cosmos_embed_model --source-only; then
    fail "CE1 OSS requires the release-approved model ID and revision."
  fi

  if [[ "$COSMOS_EMBED_MODEL_VARIANT" != "224p" ]]; then
    fail "COSMOS_EMBED_MODEL_VARIANT must be 224p for the CVDS 256-d CE1 contract."
  fi

  if [[ -n "${COSMOS_EMBED_MODEL_PATH:-}" || -n "${COSMOS_EMBED_WEIGHTS_DIR:-}" ]]; then
    if [[ -n "${COSMOS_EMBED_MODEL_HOST_PATH:-}" ]]; then
      check_not_placeholder COSMOS_EMBED_MODEL_HOST_PATH "/path/to/cosmos-embed1"
      if [[ -n "${COSMOS_EMBED_MODEL_VALIDATION_PATH:-}" ]]; then
        local model_validation_path="$COSMOS_EMBED_MODEL_VALIDATION_PATH"
        check_readable_directory \
          "COSMOS_EMBED_MODEL_HOST_PATH validation mount" \
          "$model_validation_path"
      else
        local model_validation_path="$COSMOS_EMBED_MODEL_HOST_PATH"
        if [[ ! -d "$model_validation_path" ]]; then
          fail "COSMOS_EMBED_MODEL_HOST_PATH points to '${model_validation_path}', but the CE1 OSS model directory does not exist. Download the configured snapshot with: $(ce1_model_download_command)"
        fi
        check_readable_directory \
          "COSMOS_EMBED_MODEL_HOST_PATH" \
          "$model_validation_path"
      fi
      check_cosmos_embed_model_files "$model_validation_path"
    else
      fail "COSMOS_EMBED_MODEL_HOST_PATH is not set. Set it to the host directory containing the CE1 weights mounted at ${COSMOS_EMBED_MODEL_PATH}."
    fi
    log_info "CE1 OSS model files are complete and valid: ${COSMOS_EMBED_MODEL_HOST_PATH}"
    return
  fi

  if [[ "${COSMOS_EMBED_ALLOW_HF_DOWNLOAD,,}" != "true" ]]; then
    fail "CE1 OSS PyTorch requires COSMOS_EMBED_MODEL_PATH or COSMOS_EMBED_WEIGHTS_DIR. Set COSMOS_EMBED_ALLOW_HF_DOWNLOAD=true only for explicit Hugging Face model loading."
  fi

  if [[ -z "${COSMOS_EMBED_HF_MODEL_ID:-}" ]]; then
    fail "COSMOS_EMBED_HF_MODEL_ID must not be empty when COSMOS_EMBED_ALLOW_HF_DOWNLOAD=true."
  fi

  if [[ -n "${HF_TOKEN:-}" || -n "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then
    log_info "CE1 OSS Hugging Face model loading has an auth token configured."
    return
  fi

  if hf_model_cache_exists "$COSMOS_EMBED_HF_MODEL_ID" "$COSMOS_EMBED_HF_REVISION"; then
    log_info "CE1 OSS Hugging Face model loading will use an existing local cache."
    return
  fi

  fail "COSMOS_EMBED_ALLOW_HF_DOWNLOAD=true requires HF_TOKEN or HUGGING_FACE_HUB_TOKEN, or cached Hugging Face files for ${COSMOS_EMBED_HF_MODEL_ID} at revision ${COSMOS_EMBED_HF_REVISION}."
}


log_info "Starting environment validation..."

if [[ ! -f "${ENV_FILE}" ]]; then
  if [[ -f "${ENV_TEMPLATE}" ]]; then
    log_info "'.env' not found. Copying from template..."
    cp "${ENV_TEMPLATE}" "${ENV_FILE}"
    log_warn "Created a fresh .env from template. Please review and update placeholder values before re-running."
    exit 1
  else
    fail "'.env' file is missing and template '.env.example' not found at ${ROOT_DIR}."
  fi
fi

SELECTED_VECTOR_DB_BACKEND="${VECTOR_DB_BACKEND:-}"
declare -A ce1_environment_overrides=()
while IFS= read -r setting; do
  case "$setting" in
    COSMOS_EMBED_*|CAPTION_EMBED_*|HF_*|HUGGING_FACE_HUB_TOKEN)
      ce1_environment_overrides["$setting"]="${!setting}"
      ;;
  esac
done < <(compgen -e)
set -a
source "${ENV_FILE}"
set +a
for setting in "${!ce1_environment_overrides[@]}"; do
  export "$setting=${ce1_environment_overrides[$setting]}"
done
VECTOR_DB_BACKEND="${SELECTED_VECTOR_DB_BACKEND:-${VECTOR_DB_BACKEND:-milvus}}"

# Compose defaults only apply when variables are unset. A local .env can contain
# empty overrides, so normalize optional knobs here before validation.
: "${COSMOS_EMBED_GPUS:=1}"
: "${CRADIO_V4_NIM_GPUS:=1}"
: "${CRADIO_V4_NIM_URI:=http://cradio-v4-nim:8000}"
: "${COSMOS_REASON_GPUS:=1}"
: "${CAPTION_EMBED_PROVIDER:=nemotron3}"
case "${CAPTION_EMBED_PROVIDER}" in
  qwen3)
    : "${CAPTION_EMBED_MODEL:=qwen3-embedding}"
    : "${CAPTION_EMBED_DIM:=4096}"
    : "${CAPTION_EMBED_ENDPOINT_PATH:=/v1/embeddings}"
    : "${CAPTION_EMBED_HEALTH_PATH:=/health}"
    : "${CAPTION_EMBED_REQUEST_FORMAT:=openai}"
    : "${CAPTION_EMBED_EMBEDDING_TYPE:=}"
    : "${CAPTION_EMBED_MODALITY:=}"
    : "${CAPTION_EMBED_QUERY_INPUT_TYPE:=}"
    : "${CAPTION_EMBED_PASSAGE_INPUT_TYPE:=}"
    : "${CAPTION_EMBED_QUERY_PREFIX:=}"
    : "${CAPTION_EMBED_PASSAGE_PREFIX:=}"
    : "${CAPTION_EMBED_TRUNCATE:=}"
    ;;
  nemotron3)
    : "${CAPTION_EMBED_IMAGE:=docker.io/vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1}"
    : "${CAPTION_EMBED_NIM_IMAGE:=${CAPTION_EMBED_IMAGE}}"
    : "${CAPTION_EMBED_MODEL:=nvidia/Nemotron-3-Embed-8B-BF16}"
    : "${CAPTION_EMBED_DIM:=4096}"
    : "${CAPTION_EMBED_ENDPOINT_PATH:=/v2/embed}"
    : "${CAPTION_EMBED_HEALTH_PATH:=/health}"
    : "${CAPTION_EMBED_REQUEST_FORMAT:=cohere_v2}"
    : "${CAPTION_EMBED_EMBEDDING_TYPE:=float}"
    : "${CAPTION_EMBED_MODALITY:=}"
    : "${CAPTION_EMBED_QUERY_INPUT_TYPE:=query}"
    : "${CAPTION_EMBED_PASSAGE_INPUT_TYPE:=document}"
    : "${CAPTION_EMBED_QUERY_PREFIX:=}"
    : "${CAPTION_EMBED_PASSAGE_PREFIX:=}"
    : "${CAPTION_EMBED_TRUNCATE:=END}"
    ;;
  *)
    fail "CAPTION_EMBED_PROVIDER must be 'qwen3' or 'nemotron3'. Current value: '${CAPTION_EMBED_PROVIDER}'."
    ;;
esac
: "${CAPTION_EMBED_NIM_GPUS:=1}"
: "${CRADIO_V4_MAX_PIXELS:=262144}"
: "${VECTOR_DB_BACKEND:=milvus}"
: "${LANCEDB_URI:=/app/data/lancedb}"
: "${MILVUS_IMAGE:=milvusdb/milvus:v2.6.4-gpu@sha256:9434b13b71f7e44ee2696293fa54556a2c337edf733d16da154b0b16789de8d0}"
: "${MILVUS_ENABLE_GPU:=true}"
: "${NIM_TRITON_LOG_VERBOSE:=0}"
: "${NIM_LOG_LEVEL:=DEFAULT}"
: "${VISUAL_SEARCH_LOG_LEVEL:=DEBUG}"
: "${NIM_MAX_MODEL_LEN:=4096}"
: "${NIM_VIDEO_PRUNING_RATE:=0}"
: "${NIM_GPU_MEMORY_UTILIZATION:=0.5}"
: "${NIM_KVCACHE_PERCENT:=0.5}"
: "${NIM_MAX_NUM_SEQS:=16}"
: "${NIM_MAX_NUM_BATCHED_TOKENS:=4096}"
: "${CAPTION_EMBED_NIM_URL:=http://caption-embedding-nim:8000}"
: "${CAPTION_EMBED_BATCH:=64}"
: "${REFINEMENT_RUNNER_MODE:=disabled}"
: "${COSMOS_REASON_URL:=http://cosmos-reason:8000}"
: "${COSMOS_REASON_MODEL:=nvidia/cosmos3-nano-reasoner}"
: "${REFINEMENT_PLANNER_MODEL:=qwen/qwen3.5-35b-a3b}"
: "${REFINEMENT_JUDGE_MODEL:=qwen/qwen3.5-35b-a3b}"
: "${REFINEMENT_VLM_MODEL:=${COSMOS_REASON_MODEL}}"
: "${REFINEMENT_VLM_BASE_URL:=${COSMOS_REASON_URL}/v1}"
: "${REFINEMENT_MAX_CANDIDATES:=100}"
: "${REFINEMENT_CONTEXT_TTL_SECONDS:=21600}"
: "${REFINEMENT_JOB_RETENTION_SECONDS:=86400}"
: "${REFINEMENT_QUEUE_TTL_SECONDS:=3600}"
: "${REFINEMENT_MAX_QUEUED_JOBS:=1000}"
: "${REFINEMENT_MAX_QUEUED_JOBS_PER_COLLECTION:=100}"
: "${REFINEMENT_DB_POOL_MIN_SIZE:=1}"
: "${REFINEMENT_DB_POOL_MAX_SIZE:=8}"
: "${REFINEMENT_DB_POOL_ACQUIRE_TIMEOUT_SECONDS:=30}"
: "${REFINEMENT_WORKER_PURGE_INTERVAL_SECONDS:=300}"

: "${COSMOS_EMBED_SERVICE_MODE:=oss}"
: "${COSMOS_EMBED_BACKEND:=pytorch}"
: "${COSMOS_EMBED_MODEL_VARIANT:=224p}"
: "${COSMOS_EMBED_ALLOW_HF_DOWNLOAD:=false}"
: "${COSMOS_EMBED_HF_MODEL_ID:=nvidia/Cosmos-Embed1-224p}"
: "${COSMOS_EMBED_LOCAL_FILES_ONLY:=true}"
: "${COSMOS_EMBED_MAX_MEDIA_BYTES:=100663296}"
: "${COSMOS_EMBED_MEDIA_DOWNLOAD_TIMEOUT_SECONDS:=300}"

# Prefer the service-neutral URI while retaining the legacy setting.
COSMOS_EMBED_NIM_URI="${COSMOS_EMBED_URI:-${COSMOS_EMBED_NIM_URI:-http://cosmos-embed:8000}}"

# Required values
check_required DATA_DIR
check_required AWS_ACCESS_KEY_ID
check_required AWS_SECRET_ACCESS_KEY
check_required COSMOS_EMBED_NIM_URI
check_required CRADIO_V4_NIM_URI
check_required COSMOS_REASON_URL
check_required COSMOS_REASON_MODEL
check_required CAPTION_EMBED_MODEL
check_required ALLOWED_PIPELINES

# Validate core values
check_not_placeholder DATA_DIR "/path/to/your/data"

log_info "Data directory: ${DATA_DIR}"
check_readable_directory DATA_DIR "${DATA_DIR_VALIDATION_PATH:-$DATA_DIR}"
log_info "Data directory is readable."



if [[ "$COSMOS_EMBED_SERVICE_MODE" != "oss" ]]; then
  fail "COSMOS_EMBED_SERVICE_MODE must be oss; got '${COSMOS_EMBED_SERVICE_MODE}'."
fi
check_cosmos_embed_oss_config
check_boolean COSMOS_EMBED_LOCAL_FILES_ONLY
check_integer COSMOS_EMBED_MAX_MEDIA_BYTES 1
check_integer COSMOS_EMBED_MEDIA_DOWNLOAD_TIMEOUT_SECONDS 1
if [[ -n "${COSMOS_EMBED_PRESIGNED_URL_ENDPOINT_URL:-}" ]]; then
  check_uri COSMOS_EMBED_PRESIGNED_URL_ENDPOINT_URL
fi

# Numeric validations
check_integer GUNICORN_PORT 1
check_integer GUNICORN_WORKERS 1
check_integer GUNICORN_TIMEOUT 30
check_integer MAX_DOCS_PER_UPLOAD 1
check_integer COSMOS_EMBED_GPUS 0
check_integer CRADIO_V4_NIM_GPUS 0
check_integer COSMOS_REASON_GPUS 0
check_integer CAPTION_EMBED_NIM_GPUS 0
check_integer CRADIO_V4_MAX_PIXELS 1
check_integer CAPTION_EMBED_DIM 1
check_integer CAPTION_EMBED_BATCH 1
check_integer NIM_TRITON_LOG_VERBOSE 0
check_integer NIM_MAX_NUM_SEQS 1
check_integer NIM_MAX_NUM_BATCHED_TOKENS 1
check_integer REFINEMENT_MAX_CANDIDATES 1
check_integer REFINEMENT_CONTEXT_TTL_SECONDS 60
check_integer REFINEMENT_JOB_RETENTION_SECONDS 60
check_integer REFINEMENT_QUEUE_TTL_SECONDS 60
check_integer REFINEMENT_MAX_QUEUED_JOBS 1
check_integer REFINEMENT_MAX_QUEUED_JOBS_PER_COLLECTION 1
check_integer REFINEMENT_DB_POOL_MIN_SIZE 1
check_integer REFINEMENT_DB_POOL_MAX_SIZE 1
check_integer REFINEMENT_DB_POOL_ACQUIRE_TIMEOUT_SECONDS 1
check_integer REFINEMENT_WORKER_PURGE_INTERVAL_SECONDS 10
case "$VECTOR_DB_BACKEND" in
  milvus)
    check_boolean MILVUS_ENABLE_GPU
    ;;
  lancedb)
    [[ "$LANCEDB_URI" == /app/data/lancedb ]] || fail "Compose LanceDB requires LANCEDB_URI=/app/data/lancedb on its persistent volume."
    ;;
  *) fail "VECTOR_DB_BACKEND must be milvus or lancedb." ;;
esac

if (( NIM_TRITON_LOG_VERBOSE > 1 )); then
  log_warn "NIM_TRITON_LOG_VERBOSE is greater than 1. High verbosity can produce large logs."
fi

if ! [[ "${NIM_GPU_MEMORY_UTILIZATION}" =~ ^(0(\.[0-9]+)?|1(\.0+)?)$ ]]; then
  fail "NIM_GPU_MEMORY_UTILIZATION must be a decimal between 0 and 1. Current value: '${NIM_GPU_MEMORY_UTILIZATION}'."
fi

if ! [[ "${NIM_KVCACHE_PERCENT}" =~ ^(0(\.[0-9]+)?|1(\.0+)?)$ ]]; then
  fail "NIM_KVCACHE_PERCENT must be a decimal between 0 and 1. Current value: '${NIM_KVCACHE_PERCENT}'."
fi

if [[ "$VECTOR_DB_BACKEND" == "milvus" && "$MILVUS_ENABLE_GPU" == "true" ]]; then
  check_cuda_devices MILVUS_CUDA_VISIBLE_DEVICES
fi

# URI validations
check_uri COSMOS_EMBED_NIM_URI
check_uri CRADIO_V4_NIM_URI
check_path CAPTION_EMBED_ENDPOINT_PATH
check_path CAPTION_EMBED_HEALTH_PATH

case "${CAPTION_EMBED_REQUEST_FORMAT}" in
  openai|cohere_v2)
    ;;
  *)
    fail "CAPTION_EMBED_REQUEST_FORMAT must be 'openai' or 'cohere_v2'. Current value: '${CAPTION_EMBED_REQUEST_FORMAT}'."
    ;;
esac
check_uri COSMOS_REASON_URL

case "$REFINEMENT_RUNNER_MODE" in
  disabled)
    ;;
  simulated)
    check_required REFINEMENT_MEDIA_CREDENTIALS_ALLOWLIST
    check_required REFINEMENT_MEDIA_S3_ALLOWLIST
    ;;
  hosted_openai|hosted_nim)
    check_required REFINEMENT_PLANNER_BASE_URL
    check_required REFINEMENT_JUDGE_BASE_URL
    check_required REFINEMENT_VLM_BASE_URL
    check_required REFINEMENT_PLANNER_MODEL
    check_required REFINEMENT_JUDGE_MODEL
    check_required REFINEMENT_VLM_MODEL
    check_uri REFINEMENT_PLANNER_BASE_URL
    check_uri REFINEMENT_JUDGE_BASE_URL
    check_uri REFINEMENT_VLM_BASE_URL
    check_required REFINEMENT_MEDIA_CREDENTIALS_ALLOWLIST
    check_required REFINEMENT_MEDIA_S3_ALLOWLIST
    ;;
  *)
    fail "REFINEMENT_RUNNER_MODE must be disabled, simulated, or hosted_openai. Current value: '${REFINEMENT_RUNNER_MODE}'."
    ;;
esac

if (( REFINEMENT_DB_POOL_MAX_SIZE < REFINEMENT_DB_POOL_MIN_SIZE )); then
  fail "REFINEMENT_DB_POOL_MAX_SIZE must be greater than or equal to REFINEMENT_DB_POOL_MIN_SIZE."
fi

if [[ -n "${AWS_ENDPOINT_URL-}" ]]; then
  check_uri AWS_ENDPOINT_URL
fi

if [[ -n "${CAPTION_PG_URL-}" && ! "$CAPTION_PG_URL" =~ ^postgres(ql)?:// ]]; then
  fail "CAPTION_PG_URL must start with postgresql://. Current value: '${CAPTION_PG_URL}'."
fi

if [[ -n "${REFINEMENT_DB_URL-}" && ! "$REFINEMENT_DB_URL" =~ ^postgres(ql)?:// ]]; then
  fail "REFINEMENT_DB_URL must start with postgresql://. Current value: '${REFINEMENT_DB_URL}'."
fi

# Log level validations
check_log_level NIM_LOG_LEVEL "DEFAULT INFO WARNING ERROR"
check_log_level VISUAL_SEARCH_LOG_LEVEL "DEBUG INFO WARNING ERROR CRITICAL"

# AWS defaults (acceptable for LocalStack)
if [[ "$AWS_ACCESS_KEY_ID" == "test" && "$AWS_SECRET_ACCESS_KEY" == "test" ]]; then
  log_info "Using AWS test credentials (expected for LocalStack)."
fi

log_info "Environment validation completed successfully."
