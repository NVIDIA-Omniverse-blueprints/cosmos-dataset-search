#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Ingest an image dataset into the deployed CDS cluster's C-Radio collections
# (simple and pyramid pipelines).
#
# This wraps scripts/ingest_cradio_dataset.py with the same deployment
# conventions used by infra/blueprint/ingest_custom_videos.sh:
#   * Reads cluster ingress hostname via kubectl
#   * Creates a Kubernetes secret with AWS credentials so the visual-search
#     service can fetch presigned URLs out of S3
#   * Defaults pyramid ingestion to 5000 images (35x heavier than simple)
#
# Required environment variables:
#   S3_BUCKET_NAME            Target S3 bucket (same one used by ingest_custom_videos.sh)
#   AWS_ACCESS_KEY_ID         AWS credentials with read/write on the bucket
#   AWS_SECRET_ACCESS_KEY
#
# Optional environment variables:
#   AWS_SESSION_TOKEN         For temporary (ASIA*) credentials
#   AWS_REGION                Defaults to us-east-2 if not set
#   IMAGE_SOURCE              flickr30k (default) | image_search_benchmark | directory
#   DATA_DIR                  Filesystem dir for image_search_benchmark/directory
#   SIMPLE_LIMIT              Image cap for the simple pipeline (default: full dataset)
#   PYRAMID_LIMIT             Image cap for the pyramid pipeline (default: 5000)
#   COLLECTION_PREFIX         Collection-name prefix (default: cradio-ingest)
#   BATCH_SIZE                Documents per ingest POST (default: 8)
#   WAIT_FOR_INDEX            Set to 1 to block until indexer catches up
#   STATE_FILE                JSON state output path (default: ./cradio_ingest_state.json)
#
# Usage:
#   export S3_BUCKET_NAME=my-cluster-bucket
#   export AWS_ACCESS_KEY_ID=...
#   export AWS_SECRET_ACCESS_KEY=...
#   bash infra/blueprint/ingest_cradio_dataset.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

VENV_PATH="$REPO_ROOT/.venv/bin/activate"
if [ -f "$VENV_PATH" ]; then
  echo "Activating virtual environment..."
  # shellcheck disable=SC1090
  source "$VENV_PATH"
fi

: "${S3_BUCKET_NAME:?S3_BUCKET_NAME is required}"
: "${AWS_ACCESS_KEY_ID:?AWS_ACCESS_KEY_ID is required}"
: "${AWS_SECRET_ACCESS_KEY:?AWS_SECRET_ACCESS_KEY is required}"

AWS_REGION="${AWS_REGION:-us-east-2}"
IMAGE_SOURCE="${IMAGE_SOURCE:-flickr30k}"
DATA_DIR="${DATA_DIR:-}"
SIMPLE_LIMIT="${SIMPLE_LIMIT:-}"
PYRAMID_LIMIT="${PYRAMID_LIMIT:-5000}"
COLLECTION_PREFIX="${COLLECTION_PREFIX:-cradio-ingest}"
BATCH_SIZE="${BATCH_SIZE:-8}"
WAIT_FOR_INDEX="${WAIT_FOR_INDEX:-0}"
STATE_FILE="${STATE_FILE:-$REPO_ROOT/cradio_ingest_state.json}"

KUBECTL_CMD="docker exec cds-deployment kubectl"

# Discover ingress hostname.
VS_API=$($KUBECTL_CMD get ingress simple-ingress -o jsonpath='{.status.loadBalancer.ingress[0].hostname}')
if [ -z "$VS_API" ]; then
  echo "Failed to resolve ingress hostname for 'simple-ingress'." >&2
  exit 1
fi
API_ENDPOINT="https://$VS_API/api"
echo "Visual-search API: $API_ENDPOINT"

# Provision/refresh a K8s secret the visual-search pod can use to fetch
# presigned URLs from S3 (matches the convention in ingest_custom_videos.sh).
SECRETS_NAME="${S3_BUCKET_NAME}-secrets-videos"
if $KUBECTL_CMD get secret "$SECRETS_NAME" >/dev/null 2>&1; then
  echo "Kubernetes secret '$SECRETS_NAME' already exists. Deleting and recreating..."
  $KUBECTL_CMD delete secret "$SECRETS_NAME"
fi
echo "Creating Kubernetes secret '$SECRETS_NAME' with AWS credentials..."
$KUBECTL_CMD create secret generic "$SECRETS_NAME" \
  --from-literal=aws_access_key_id="$AWS_ACCESS_KEY_ID" \
  --from-literal=aws_secret_access_key="$AWS_SECRET_ACCESS_KEY" \
  --from-literal=aws_region="$AWS_REGION"

EXTRA_ARGS=()
if [ -n "$SIMPLE_LIMIT" ]; then
  EXTRA_ARGS+=("--limit" "$SIMPLE_LIMIT")
fi
if [ "$IMAGE_SOURCE" != "flickr30k" ]; then
  if [ -z "$DATA_DIR" ]; then
    echo "DATA_DIR is required for IMAGE_SOURCE=$IMAGE_SOURCE" >&2
    exit 1
  fi
  EXTRA_ARGS+=("--data-dir" "$DATA_DIR")
fi
if [ "$WAIT_FOR_INDEX" = "1" ]; then
  EXTRA_ARGS+=("--wait-for-index")
fi

echo "Running scripts/ingest_cradio_dataset.py"
python "$REPO_ROOT/scripts/ingest_cradio_dataset.py" \
  --api-endpoint "$API_ENDPOINT" \
  --no-verify-ssl \
  --image-source "$IMAGE_SOURCE" \
  --pipelines simple,pyramid \
  --collection-prefix "$COLLECTION_PREFIX" \
  --bucket "$S3_BUCKET_NAME" \
  --s3-key-prefix "$COLLECTION_PREFIX" \
  --storage-secrets-tag "$SECRETS_NAME" \
  --storage-template "s3://$S3_BUCKET_NAME/$COLLECTION_PREFIX/{{filename}}" \
  --pyramid-limit "$PYRAMID_LIMIT" \
  --batch-size "$BATCH_SIZE" \
  --state-file "$STATE_FILE" \
  "${EXTRA_ARGS[@]}"

echo ""
echo "Ingestion complete. State summary: $STATE_FILE"
if command -v jq >/dev/null 2>&1; then
  jq '.results[] | {pipeline, collection_id, images_uploaded, documents_ingested, indexed_count, failures: (.failures | length)}' \
    "$STATE_FILE" || true
fi
