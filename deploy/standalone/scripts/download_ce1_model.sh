#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

LOG_PREFIX="[download-ce1-model]"
STANDALONE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "${STANDALONE_DIR}/../.." && pwd)"
ENV_FILE="${STANDALONE_DIR}/.env"

fail() {
  printf '%s[ERROR] %s\n' "$LOG_PREFIX" "$1" >&2
  exit 1
}

if [[ ! -f "$ENV_FILE" ]]; then
  fail "${ENV_FILE} is missing. Copy deploy/standalone/.env.example to deploy/standalone/.env and configure it first."
fi

set -a
source "$ENV_FILE"
set +a

: "${COSMOS_EMBED_MODEL_HOST_PATH:=${HOME}/.cache/cosmos-embed1}"

if [[ -z "${COSMOS_EMBED_HF_MODEL_ID:-}" ]]; then
  fail "COSMOS_EMBED_HF_MODEL_ID is empty. Set it in deploy/standalone/.env."
fi
if [[ -z "${COSMOS_EMBED_HF_REVISION:-}" ]]; then
  fail "COSMOS_EMBED_HF_REVISION is empty. Set it in deploy/standalone/.env."
fi

MODEL_INTEGRITY_CHECKER="${REPO_ROOT}/src/cosmos_embed_oss/model_integrity.py"
if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  PYTHON="${REPO_ROOT}/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON="$(command -v python3)"
else
  fail "Python 3.10 or newer is required to verify the approved CE1 snapshot."
fi

verify_model() {
  "$PYTHON" "$MODEL_INTEGRITY_CHECKER" \
    --model-id "$COSMOS_EMBED_HF_MODEL_ID" \
    --revision "$COSMOS_EMBED_HF_REVISION" "$@"
}

# Reject unsupported revisions before invoking the network or changing files.
verify_model --source-only
if [[ -L "$COSMOS_EMBED_MODEL_HOST_PATH" ]]; then
  fail "COSMOS_EMBED_MODEL_HOST_PATH must name a directory, not a symbolic link."
fi
COSMOS_EMBED_MODEL_HOST_PATH="$("$PYTHON" -c \
  'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' \
  "$COSMOS_EMBED_MODEL_HOST_PATH")"
if [[ "$COSMOS_EMBED_MODEL_HOST_PATH" == / || \
  ( -e "$COSMOS_EMBED_MODEL_HOST_PATH" && ! -d "$COSMOS_EMBED_MODEL_HOST_PATH" ) ]]; then
  fail "COSMOS_EMBED_MODEL_HOST_PATH must name a model directory below the filesystem root."
fi

if [[ -d "$COSMOS_EMBED_MODEL_HOST_PATH" ]] && verify_model "$COSMOS_EMBED_MODEL_HOST_PATH"; then
  chmod -R a+rX "$COSMOS_EMBED_MODEL_HOST_PATH"
  printf '%s[INFO] Verified CE1 OSS model snapshot already exists at %s; skipping download.\n' \
    "$LOG_PREFIX" "$COSMOS_EMBED_MODEL_HOST_PATH"
  exit 0
fi

if [[ -x "${REPO_ROOT}/.venv/bin/hf" ]]; then
  HF_CLI="${REPO_ROOT}/.venv/bin/hf"
elif command -v hf >/dev/null 2>&1; then
  HF_CLI="$(command -v hf)"
else
  fail "The Hugging Face CLI is not installed. Run 'make install' and retry."
fi

# Download into a fresh sibling so Hugging Face metadata cannot mask damaged
# local files. Keep the existing snapshot until the entire replacement verifies.
mkdir -p "$(dirname "$COSMOS_EMBED_MODEL_HOST_PATH")"
WORK_DIR="$(mktemp -d "$(dirname "$COSMOS_EMBED_MODEL_HOST_PATH")/.ce1-download.XXXXXXXX")"
cleanup() {
  local status=$?
  if [[ -d "${WORK_DIR}/previous" && ! -e "$COSMOS_EMBED_MODEL_HOST_PATH" ]]; then
    if ! mv -- "${WORK_DIR}/previous" "$COSMOS_EMBED_MODEL_HOST_PATH"; then
      printf '%s[ERROR] Restore the previous snapshot from %s/previous.\n' "$LOG_PREFIX" "$WORK_DIR" >&2
      exit 1
    fi
  fi
  rm -rf -- "$WORK_DIR"
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

printf '%s[INFO] Downloading %s at revision %s to replace %s after verification\n' \
  "$LOG_PREFIX" \
  "$COSMOS_EMBED_HF_MODEL_ID" \
  "$COSMOS_EMBED_HF_REVISION" \
  "$COSMOS_EMBED_MODEL_HOST_PATH"
"$HF_CLI" download "$COSMOS_EMBED_HF_MODEL_ID" \
  --revision "$COSMOS_EMBED_HF_REVISION" \
  --local-dir "${WORK_DIR}/snapshot"
verify_model "${WORK_DIR}/snapshot"
chmod -R a+rX "${WORK_DIR}/snapshot"
if [[ -d "$COSMOS_EMBED_MODEL_HOST_PATH" ]]; then
  mv -- "$COSMOS_EMBED_MODEL_HOST_PATH" "${WORK_DIR}/previous"
fi
mv -- "${WORK_DIR}/snapshot" "$COSMOS_EMBED_MODEL_HOST_PATH"
printf '%s[INFO] Verified CE1 OSS model files are ready.\n' "$LOG_PREFIX"
