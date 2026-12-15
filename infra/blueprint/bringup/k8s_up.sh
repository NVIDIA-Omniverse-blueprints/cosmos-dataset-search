#!/bin/bash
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

set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
pushd "${SCRIPT_DIR}" > /dev/null || exit
trap 'popd > /dev/null' EXIT

# Use the same model override for the server and every application consumer.
# Validate before changing credentials or contacting the cluster.
COSMOS_REASON_HELM_ARGS=()
REFINEMENT_HELM_ARGS=()
case "${COSMOS_REASON_VARIANT:-nano}" in
  nano) ;;
  super)
    COSMOS_REASON_HELM_ARGS+=(--values "${SCRIPT_DIR}/cosmos-reason-super.yaml")
    REFINEMENT_HELM_ARGS+=(--values "${SCRIPT_DIR}/cosmos-reason-super.yaml")
    ;;
  *)
    echo "Error: COSMOS_REASON_VARIANT must be 'nano' or 'super'." >&2
    exit 1
    ;;
esac

REFINEMENT_LLM_VARIANT="${REFINEMENT_LLM_VARIANT-qwen}"
case "${REFINEMENT_LLM_VARIANT}" in
  qwen) ;;
  cr3-nano)
    if [[ "${COSMOS_REASON_VARIANT:-nano}" != "nano" ]]; then
      echo "Error: REFINEMENT_LLM_VARIANT=cr3-nano requires COSMOS_REASON_VARIANT=nano." >&2
      exit 1
    fi
    REFINEMENT_HELM_ARGS+=(--values "${SCRIPT_DIR}/refinement-cr3-nano.yaml")
    ;;
  *)
    echo "Error: REFINEMENT_LLM_VARIANT must be 'qwen' or 'cr3-nano'." >&2
    exit 1
    ;;
esac

AWS_BACKUP_DIR="$HOME/.aws_backup_k8s_up"
if [ -d "$HOME/.aws" ]; then
    rm -rf "$AWS_BACKUP_DIR" 2>/dev/null || true
    mv "$HOME/.aws" "$AWS_BACKUP_DIR"
fi
trap 'if [ -d "$AWS_BACKUP_DIR" ]; then rm -rf "$HOME/.aws" 2>/dev/null || true; mv "$AWS_BACKUP_DIR" "$HOME/.aws"; fi; popd > /dev/null' EXIT

source ./configuration.sh
source ./vector_database.sh

# Permit only the deployment bucket unless an operator explicitly selects
# additional trusted video storage origins. Escape commas for Helm's parser.
PYRAMID_VIDEO_ORIGINS="${COSMOS_PYRAMID_VIDEO_ALLOWED_ORIGINS-https://${S3_BUCKET_NAME}.s3.${AWS_REGION}.amazonaws.com,https://${S3_BUCKET_NAME}.s3.amazonaws.com}"
if [[ -n "${CUSTOM_S3_BUCKET_NAME:-}" && "${CUSTOM_S3_BUCKET_NAME}" != "${S3_BUCKET_NAME}" ]]; then
  case ",${PYRAMID_VIDEO_ORIGINS}," in
    *",https://${CUSTOM_S3_BUCKET_NAME}.s3.${AWS_REGION}.amazonaws.com,"*|*",https://${CUSTOM_S3_BUCKET_NAME}.s3.amazonaws.com,"*) ;;
    *) echo "Warning: CUSTOM_S3_BUCKET_NAME is outside the pyramidal video origin allowlist. Set COSMOS_PYRAMID_VIDEO_ALLOWED_ORIGINS to include its exact origin before ingesting its videos." >&2 ;;
  esac
fi
PYRAMID_VIDEO_HELM_ARGS=(
  --set-string "env.COSMOS_PYRAMID_VIDEO_ALLOWED_ORIGINS=${PYRAMID_VIDEO_ORIGINS//,/\\,}"
)

# CI can omit optional model services; ordinary bring-up keeps them enabled.
COSMOS_REASON_ENABLED="${COSMOS_REASON_ENABLED-true}"
CAPTION_EMBEDDING_ENABLED="${CAPTION_EMBEDDING_ENABLED-true}"
for flag in COSMOS_REASON_ENABLED CAPTION_EMBEDDING_ENABLED; do
  if [[ "${!flag}" != "true" && "${!flag}" != "false" ]]; then
    echo "Error: ${flag} must be 'true' or 'false'." >&2
    exit 1
  fi
done

REFINEMENT_HELM_ARGS+=(
  "${VECTOR_DATABASE_HELM_ARGS[@]}"
  --set "cosmosReason.enabled=${COSMOS_REASON_ENABLED}"
)
if [ "${REFINEMENT_ENABLED+x}" = "x" ]; then
  if [[ "${REFINEMENT_ENABLED}" != "true" && "${REFINEMENT_ENABLED}" != "false" ]]; then
    echo "Error: REFINEMENT_ENABLED must be 'true' or 'false'." >&2
    exit 1
  fi
  REFINEMENT_HELM_ARGS+=(--set "refinement.enabled=${REFINEMENT_ENABLED}")
fi
# The refinement worker must never receive an allow-all S3 policy. By default,
# bind it to the bucket created by this bring-up and its dedicated credential
# Secret. Operators may add narrowly scoped customer prefixes and Secret names
# through the corresponding comma-separated environment variables.
REFINEMENT_MEDIA_S3_ALLOWLIST_VALUE="${REFINEMENT_MEDIA_S3_ALLOWLIST:-s3://${S3_BUCKET_NAME}/}"
REFINEMENT_MEDIA_CREDENTIALS_ALLOWLIST_VALUE="${REFINEMENT_MEDIA_CREDENTIALS_ALLOWLIST:-s3-access-sa}"
REFINEMENT_HELM_ARGS+=(
  --set-string "refinement.media.s3Allowlist=${REFINEMENT_MEDIA_S3_ALLOWLIST_VALUE}"
)
IFS=',' read -r -a REFINEMENT_MEDIA_SECRETS <<< "${REFINEMENT_MEDIA_CREDENTIALS_ALLOWLIST_VALUE}"
for secret_index in "${!REFINEMENT_MEDIA_SECRETS[@]}"; do
  secret_name="${REFINEMENT_MEDIA_SECRETS[${secret_index}]//[[:space:]]/}"
  if [ -z "${secret_name}" ]; then
    echo "Error: REFINEMENT_MEDIA_CREDENTIALS_ALLOWLIST contains an empty Secret name." >&2
    exit 1
  fi
  REFINEMENT_HELM_ARGS+=(
    --set-string "refinement.media.allowedCredentialSecrets[${secret_index}]=${secret_name}"
  )
done

: "${METADATA_POSTGRES_IMAGE:?Set the PostgreSQL image}"
REFINEMENT_MANIFEST=$(helm template visual-search ./visual-search "${CDS_IMAGE_ARGS[@]}" \
  --values values.yaml \
  "${REFINEMENT_HELM_ARGS[@]}" \
  --show-only templates/refinement-worker-deployment.yaml)
if grep -q '^kind: Deployment$' <<< "${REFINEMENT_MANIFEST}" && [[ "${COSMOS_REASON_ENABLED}" != "true" ]]; then
  echo "Error: refinement requires COSMOS_REASON_ENABLED=true." >&2
  exit 1
fi

# Renamed releases cannot adopt the old PVCs. Require an explicit migration
# before installing duplicate model servers that compete for the same GPUs.
LEGACY_MODEL_RELEASES=$(helm list --deployed --failed --pending --uninstalling \
  --short --filter '^(cosmos-reason-nim|qwen-refinement-nim)$')
if [[ -n "${LEGACY_MODEL_RELEASES}" ]]; then
  echo "Error: legacy model releases must be migrated before bring-up:" >&2
  echo "${LEGACY_MODEL_RELEASES}" >&2
  echo "See docs/guides/refinement-guide.md#model-service-name-migration." >&2
  exit 1
fi

# cluster_up.sh creates this StorageClass for fresh clusters, but k8s_up.sh is
# also used independently for retries and existing clusters. Ensure the class
# exists before any Helm release creates PVCs; otherwise every stateful
# service remains Pending with an unbound claim.
NVIDIA_DEVICE_PLUGIN_MANIFEST="${NVIDIA_DEVICE_PLUGIN_MANIFEST:-https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/v0.17.0/deployments/static/nvidia-device-plugin.yml}"

ensure_storage_class() {
  echo "Ensuring high-performance storage class exists..."
  kubectl apply --validate=false -f high-performance-storageclass.yaml
  kubectl get storageclass high-perf-gp3
}

ready_gpu_capacity() {
  local node_selector="$1"
  local capacity_mode="${2:-free}"
  local args=()
  if [ "$capacity_mode" = "allocatable" ]; then
    args+=(--allocatable)
  fi
  python3 "${SCRIPT_DIR}/gpu_capacity.py" "$node_selector" "${args[@]}"
}

nodegroup_for_selector() {
  local node_selector="$1"

  case "$node_selector" in
    role=*)
      echo "${node_selector#role=}"
      ;;
    *)
      echo ""
      ;;
  esac
}

nodegroup_stack_failed() {
  local node_selector="$1"
  local nodegroup
  local stack_name
  local stack_status

  nodegroup=$(nodegroup_for_selector "$node_selector")
  if [ -z "$nodegroup" ] || [ -z "${CLUSTER_NAME:-}" ] || [ -z "${AWS_REGION:-}" ]; then
    return 1
  fi

  stack_name="eksctl-${CLUSTER_NAME}-nodegroup-${nodegroup}"
  stack_status=$(aws cloudformation describe-stacks \
    --region "$AWS_REGION" \
    --stack-name "$stack_name" \
    --query 'Stacks[0].StackStatus' \
    --output text 2>/dev/null || true)

  case "$stack_status" in
    *FAILED*|*ROLLBACK*)
      echo "ERROR: nodegroup stack $stack_name is $stack_status; GPU nodes for ${node_selector} will not appear."
      aws cloudformation describe-stack-events \
        --region "$AWS_REGION" \
        --stack-name "$stack_name" \
        --query "StackEvents[?contains(ResourceStatus, 'FAILED') || contains(ResourceStatus, 'ROLLBACK')].[Timestamp,LogicalResourceId,ResourceStatus,ResourceStatusReason]" \
        --output table || true
      return 0
      ;;
  esac

  return 1
}

wait_for_gpu_capacity() {
  local node_selector="$1"
  local expected_gpus="$2"
  local timeout_seconds="${3:-1800}"
  local capacity_mode="${4:-free}"
  local poll_seconds=30
  local start_time
  start_time=$(date +%s)

  echo "Waiting for at least ${expected_gpus} ${capacity_mode} GPU(s) on Ready nodes matching ${node_selector}..."
  while true; do
    ready_gpus=$(ready_gpu_capacity "$node_selector" "$capacity_mode")

    if [ "${ready_gpus:-0}" -ge "$expected_gpus" ]; then
      echo "Found ${ready_gpus} ${capacity_mode} GPU(s) on Ready nodes matching ${node_selector}."
      return 0
    fi

    if nodegroup_stack_failed "$node_selector"; then
      return 1
    fi

    if [ $(( $(date +%s) - start_time )) -ge "$timeout_seconds" ]; then
      echo "ERROR: timed out waiting for ${expected_gpus} ${capacity_mode} GPU(s) on ${node_selector}; found ${ready_gpus:-0}"
      kubectl get nodes -l "$node_selector" -o wide || true
      kubectl get pods -n kube-system -l name=nvidia-device-plugin-ds -o wide || true
      kubectl describe nodes -l "$node_selector" || true
      return 1
    fi

    echo "Found ${ready_gpus:-0}/${expected_gpus} ${capacity_mode} GPU(s); retrying in ${poll_seconds}s..."
    kubectl get nodes -l "$node_selector" -o wide || true
    sleep "$poll_seconds"
  done
}

wait_for_cvs_gpu_capacity() {
  # Device-plugin readiness also applies to upgrades with GPUs already in use.
  wait_for_gpu_capacity role=cvs-gpu 1 "${CVS_GPU_READY_TIMEOUT_SECONDS:-1800}" allocatable
}

wait_for_nvidia_device_plugin() {
  local timeout_seconds="${NVIDIA_DEVICE_PLUGIN_DISCOVERY_TIMEOUT_SECONDS:-120}"
  local start_time last_error remaining request_timeout
  if [[ ! "$timeout_seconds" =~ ^(0|[1-9][0-9]*)$ ]]; then
    echo "Error: NVIDIA_DEVICE_PLUGIN_DISCOVERY_TIMEOUT_SECONDS must be nonnegative integer seconds." >&2
    return 1
  fi
  start_time=$(date +%s)
  while true; do
    remaining=$((timeout_seconds - ($(date +%s) - start_time)))
    request_timeout=$((remaining > 0 && remaining < 10 ? remaining : 10))
    if last_error=$(kubectl get daemonset -n kube-system nvidia-device-plugin-daemonset \
      --request-timeout="${request_timeout}s" 2>&1); then
      return 0
    fi
    remaining=$((timeout_seconds - ($(date +%s) - start_time)))
    if [ "$remaining" -le 0 ]; then
      echo "Error: timed out discovering NVIDIA device plugin daemonset. Last kubectl error: ${last_error}" >&2
      return 1
    fi
    echo "Waiting for NVIDIA device plugin daemonset to be created..."
    sleep "$((remaining < 5 ? remaining : 5))"
  done
}

ensure_nvidia_device_plugin() {
  echo "Ensuring NVIDIA device plugin is installed..."
  kubectl apply --validate=false -f "${NVIDIA_DEVICE_PLUGIN_MANIFEST}"

  wait_for_nvidia_device_plugin

  HAS_EXISTS_TOL=$(kubectl get daemonset -n kube-system nvidia-device-plugin-daemonset -o json \
    | python3 -c "import json,sys; tols=json.load(sys.stdin)['spec']['template']['spec'].get('tolerations',[]); print('yes' if any(t.get('key')=='exclusive' and t.get('operator')=='Exists' for t in tols) else 'no')")
  if [ "$HAS_EXISTS_TOL" != "yes" ]; then
    echo "Patching NVIDIA device plugin to tolerate exclusive GPU node taints..."
    kubectl patch daemonset -n kube-system nvidia-device-plugin-daemonset --type='json' \
      -p='[{"op":"add","path":"/spec/template/spec/tolerations/-","value":{"key":"exclusive","operator":"Exists","effect":"NoSchedule"}}]'
  fi

  kubectl rollout status daemonset/nvidia-device-plugin-daemonset -n kube-system --timeout=15m
  wait_for_cvs_gpu_capacity
}

diagnose_deployment() {
  local deployment="$1"
  local selector

  echo "--- Diagnostics for deployment/${deployment} ---"
  kubectl get deployment "$deployment" -o wide || true
  kubectl describe deployment "$deployment" || true
  kubectl get pods -o wide || true

  selector=$(
    kubectl get deployment "$deployment" -o json 2>/dev/null \
      | python3 -c '
import json
import sys

try:
    labels = json.load(sys.stdin)["spec"]["selector"]["matchLabels"]
except (json.JSONDecodeError, KeyError):
    labels = {}

print(",".join(f"{key}={value}" for key, value in labels.items()))
'
  )
  if [ -n "${selector:-}" ]; then
    kubectl get pods -l "$selector" -o wide || true
    kubectl describe pods -l "$selector" || true
    kubectl logs -l "$selector" --all-containers --tail=100 || true
  fi

  echo "--- Recent cluster events ---"
  kubectl get events --sort-by=.lastTimestamp | tail -80 || true
}

wait_for_deployment_available() {
  local deployment="$1"
  local timeout_seconds="${2:-1800}"

  if ! kubectl wait --for=condition=Available --timeout="${timeout_seconds}s" "deployment/${deployment}"; then
    echo "ERROR: deployment/${deployment} did not become Available within ${timeout_seconds}s"
    diagnose_deployment "$deployment"
    return 1
  fi
}

./secrets.sh

# The visual-search Helm release renders and manages its Secret RBAC.
# Do not pass Helm template files directly to kubectl.

ensure_storage_class
ensure_nvidia_device_plugin

METADATA_POSTGRES_HELM_ARGS=()
if [ -n "${METADATA_POSTGRES_IMAGE:-}" ]; then
  METADATA_POSTGRES_HELM_ARGS+=(--set-string "image=${METADATA_POSTGRES_IMAGE}")
fi
helm upgrade --install metadata-db ./metadata-db \
  --values values.yaml \
  "${METADATA_POSTGRES_HELM_ARGS[@]}" \
  --set password="${METADATA_POSTGRES_PASSWORD:?METADATA_POSTGRES_PASSWORD must be set}"

COSMOS_EMBED_SERVICE_MODE="${COSMOS_EMBED_SERVICE_MODE:-oss}"
COSMOS_EMBED_HELM_ARGS=()

if [ "${COSMOS_EMBED_SERVICE_MODE}" != "oss" ]; then
  echo "Error: COSMOS_EMBED_SERVICE_MODE must be 'oss' for this release; got '${COSMOS_EMBED_SERVICE_MODE}'" >&2
  exit 1
fi
if [ -z "${COSMOS_EMBED_OSS_MODEL_PVC:-}" ]; then
  echo "Error: COSMOS_EMBED_OSS_MODEL_PVC must name a pre-provisioned PVC" >&2
  echo "Provide offline CE1 model weights through that PVC; runtime Hugging Face downloads are disabled by default." >&2
  exit 1
fi

COSMOS_EMBED_OSS_IMAGE_REPOSITORY="${COSMOS_EMBED_OSS_IMAGE_REPOSITORY:?Set the CE1 repository}"
COSMOS_EMBED_OSS_IMAGE_TAG="${COSMOS_EMBED_OSS_IMAGE_TAG:?Set the CE1 tag}"
COSMOS_EMBED_HELM_ARGS+=(
  --set-string "image.repository=${COSMOS_EMBED_OSS_IMAGE_REPOSITORY}"
  --set-string "image.tag=${COSMOS_EMBED_OSS_IMAGE_TAG}"
  --set-string "imagePullSecrets[0].name=cds-registry"
  --set-string "extraVolumes.ce1-oss-model.persistentVolumeClaim.claimName=${COSMOS_EMBED_OSS_MODEL_PVC}"
  --set-string "envVars.COSMOS_EMBED_ALLOW_HF_DOWNLOAD=${COSMOS_EMBED_ALLOW_HF_DOWNLOAD:-false}"
)
echo "Deploying CE1 OSS PyTorch image ${COSMOS_EMBED_OSS_IMAGE_REPOSITORY}:${COSMOS_EMBED_OSS_IMAGE_TAG} with model PVC ${COSMOS_EMBED_OSS_MODEL_PVC}"

helm upgrade --install cosmos-embed ./cosmos-embed \
  "${COSMOS_EMBED_HELM_ARGS[@]}" \
  --timeout 45m

verify_gpu_pool() {
  local role="$1"
  local minimum_nodes="$2"
  local ready_nodes

  for _ in $(seq 1 40); do
    ready_nodes=$(kubectl get nodes -l "role=${role}" -o json | python3 -c '
import json, sys
nodes = json.load(sys.stdin).get("items", [])
ready = 0
for node in nodes:
    conditions = node.get("status", {}).get("conditions", [])
    is_ready = any(c.get("type") == "Ready" and c.get("status") == "True" for c in conditions)
    gpu = int(node.get("status", {}).get("allocatable", {}).get("nvidia.com/gpu", "0"))
    ready += int(is_ready and gpu >= 1)
print(ready)
')
    if [ "${ready_nodes}" -ge "${minimum_nodes}" ]; then
      echo "GPU pool ${role} is ready with ${ready_nodes} schedulable GPU node(s)."
      return 0
    fi
    echo "Waiting for GPU pool ${role}: ${ready_nodes}/${minimum_nodes} ready..."
    sleep 15
  done

  echo "GPU pool ${role} did not reach the required capacity." >&2
  kubectl get nodes -L role,node.kubernetes.io/instance-type -o wide >&2 || true
  kubectl get daemonset -n kube-system nvidia-device-plugin-daemonset -o wide >&2 || true
  return 1
}

wait_for_model_service() {
  local deployment="$1"
  if kubectl rollout status "deployment/${deployment}" --timeout=120m; then
    return 0
  fi

  echo "Deployment ${deployment} did not become ready; collecting diagnostics..." >&2
  kubectl get deployment "${deployment}" -o wide >&2 || true
  kubectl get pods -l "app=${deployment}" -o wide >&2 || true
  kubectl describe pods -l "app=${deployment}" >&2 || true
  kubectl logs -l "app=${deployment}" --all-containers --tail=200 >&2 || true
  kubectl get events --sort-by=.lastTimestamp | tail -80 >&2 || true
  return 1
}

# Cosmos Reason is shared by caption generation, query rewriting, multicam,
# and refinement, so it is independent of the optional refinement worker.
if [[ "${COSMOS_REASON_ENABLED}" == "true" ]]; then
  verify_gpu_pool cosmos-reason-pool 1
  helm upgrade --install cosmos-reason ./cosmos-reason \
    --values cosmos-reason/values.yaml \
    "${COSMOS_REASON_HELM_ARGS[@]}" \
    --timeout 120m
else
  echo "Cosmos Reason is disabled; skipping its deployment and readiness wait."
  if helm status cosmos-reason >/dev/null 2>&1; then
    helm uninstall cosmos-reason
  fi
fi

if grep -q '^kind: Deployment$' <<< "${REFINEMENT_MANIFEST}" && [[ "${REFINEMENT_LLM_VARIANT}" == "qwen" ]]; then
  verify_gpu_pool qwen-refinement-pool 1

  # Start Qwen before waiting so its image pull overlaps Cosmos Reason startup.
  helm upgrade --install qwen-refinement ./qwen-refinement \
    --values qwen-refinement/values.yaml \
    --timeout 120m

  wait_for_model_service qwen-refinement
else
  echo "Qwen is not required (refinement disabled or CR3 Nano fallback selected); skipping its deployment."
  if helm status qwen-refinement >/dev/null 2>&1; then
    echo "Removing existing qwen-refinement release..."
    helm uninstall qwen-refinement
  fi
fi
if [[ "${COSMOS_REASON_ENABLED}" == "true" ]]; then
  wait_for_model_service cosmos-reason
fi

CRADIO_HELM_ARGS=()
CRADIO_IMAGE="${CRADIO_V4_NIM_IMAGE:?Set the C-Radio v4 image}"
CRADIO_PULL_SECRET="${CRADIO_V4_IMAGE_PULL_SECRET-cds-registry}"
CRADIO_HELM_ARGS+=(--set-string "image=${CRADIO_IMAGE}" --set-string "imagePullSecret=${CRADIO_PULL_SECRET}")
echo "Using C-Radio image: ${CRADIO_IMAGE}"
helm upgrade --install cradio-v4-nim ./cradio-v4-nim \
  --values cradio-v4-nim/values.yaml \
  "${CRADIO_HELM_ARGS[@]}" \
  --timeout 45m

CAPTION_EMBED_PROVIDER="${CAPTION_EMBED_PROVIDER:-nemotron3}"
: "${CAPTION_EMBED_IMAGE:=docker.io/vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1}"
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
    CAPTION_EMBED_RELEASE=caption-embedding-nim
    CAPTION_EMBED_CHART=./caption-embedding-nim
    CAPTION_EMBED_VALUES=(--values caption-embedding-nim/values.yaml
      --set-string "env.CAPTION_EMBED_MODEL=${CAPTION_EMBED_MODEL}"
      --set-string "imagePullSecret=${CAPTION_EMBED_IMAGE_PULL_SECRET:-}")
    ;;
  nemotron3)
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
    CAPTION_EMBED_RELEASE=caption-embedding-oss
    CAPTION_EMBED_CHART=./caption-embedding-oss
    CAPTION_EMBED_VALUES=(--values caption-embedding-oss/values.yaml)
    ;;
  *)
    echo "CAPTION_EMBED_PROVIDER must be 'qwen3' or 'nemotron3'; got '${CAPTION_EMBED_PROVIDER}'" >&2
    exit 1
    ;;
esac

# Both caption providers use public vLLM on the same single-GPU pool.
: "${CAPTION_EMBED_NIM_URL:=http://${CAPTION_EMBED_RELEASE}:8000}"
if [[ "${CAPTION_EMBEDDING_ENABLED}" == "true" ]]; then
  echo "Using caption embedding provider: ${CAPTION_EMBED_PROVIDER}"
  echo "Using caption embedding image: ${CAPTION_EMBED_IMAGE}"
  for previous_release in caption-embedding-nim caption-embedding-oss; do
    if [[ "${previous_release}" != "${CAPTION_EMBED_RELEASE}" ]] && \
       helm status "${previous_release}" >/dev/null 2>&1; then
      echo "Retiring previous caption provider release: ${previous_release}"
      helm uninstall "${previous_release}" --wait --cascade=foreground --timeout 45m
    fi
  done
  helm upgrade --install "${CAPTION_EMBED_RELEASE}" "${CAPTION_EMBED_CHART}" \
    "${CAPTION_EMBED_VALUES[@]}" \
    --set-string image="${CAPTION_EMBED_IMAGE}" \
    --timeout 45m
else
  echo "Caption embeddings are disabled; skipping their deployment."
  for caption_release in caption-embedding-nim caption-embedding-oss; do
    if helm status "${caption_release}" >/dev/null 2>&1; then
      helm uninstall "${caption_release}"
    fi
  done
fi

# Milvus imports are relative keys in this same deployment-owned S3 bucket.
# Destination credentials come from the visual-search service account (IRSA).
VISUAL_SEARCH_IMPORT_ARGS=(
  --set-string "env.CDS_MILVUS_IMPORT_BUCKET=${S3_BUCKET_NAME}"
  --set-string "env.CDS_MILVUS_IMPORT_ENDPOINT=https://s3.${AWS_REGION}.amazonaws.com"
  --set-string "env.CDS_MILVUS_IMPORT_MAX_BYTES=${CDS_MILVUS_IMPORT_MAX_BYTES:-8589934592}"
)

VISUAL_SEARCH_CAPTION_EMBED_ARGS=(
  --set-string "env.CAPTION_EMBED_NIM_URL=${CAPTION_EMBED_NIM_URL}"
  --set-string "env.CAPTION_EMBED_PROVIDER=${CAPTION_EMBED_PROVIDER}"
  --set-string "env.CAPTION_EMBED_MODEL=${CAPTION_EMBED_MODEL}"
  --set-string "env.CAPTION_EMBED_DIM=${CAPTION_EMBED_DIM}"
  --set-string "env.CAPTION_EMBED_ENDPOINT_PATH=${CAPTION_EMBED_ENDPOINT_PATH}"
  --set-string "env.CAPTION_EMBED_HEALTH_PATH=${CAPTION_EMBED_HEALTH_PATH}"
  --set-string "env.CAPTION_EMBED_REQUEST_FORMAT=${CAPTION_EMBED_REQUEST_FORMAT}"
  --set-string "env.CAPTION_EMBED_EMBEDDING_TYPE=${CAPTION_EMBED_EMBEDDING_TYPE}"
  --set-string "env.CAPTION_EMBED_MODALITY=${CAPTION_EMBED_MODALITY}"
  --set-string "env.CAPTION_EMBED_QUERY_INPUT_TYPE=${CAPTION_EMBED_QUERY_INPUT_TYPE}"
  --set-string "env.CAPTION_EMBED_PASSAGE_INPUT_TYPE=${CAPTION_EMBED_PASSAGE_INPUT_TYPE}"
  --set-string "env.CAPTION_EMBED_QUERY_PREFIX=${CAPTION_EMBED_QUERY_PREFIX}"
  --set-string "env.CAPTION_EMBED_PASSAGE_PREFIX=${CAPTION_EMBED_PASSAGE_PREFIX}"
  --set-string "env.CAPTION_EMBED_TRUNCATE=${CAPTION_EMBED_TRUNCATE}"
)

helm upgrade --install visual-search visual-search \
    --values values.yaml "${CDS_IMAGE_ARGS[@]}" \
    "${PYRAMID_VIDEO_HELM_ARGS[@]}" \
    "${VISUAL_SEARCH_IMPORT_ARGS[@]}" \
    "${REFINEMENT_HELM_ARGS[@]}" \
    "${VISUAL_SEARCH_CAPTION_EMBED_ARGS[@]}"

if [[ "$VECTOR_DB_BACKEND" == "milvus" ]]; then
  helm repo add milvus https://zilliztech.github.io/milvus-helm || true
  helm repo update milvus

  # Milvus GPU_CAGRA uses one GPU for dataNode indexing and one for queryNode
  # search. On first install, subtract assigned pod requests before waiting for
  # both GPUs. Existing releases already hold their GPU reservations; upgrades
  # continue to use the deployment availability check below.
  if ! helm status milvus >/dev/null 2>&1; then
    wait_for_gpu_capacity role=cvs-gpu "${CVS_MILVUS_GPU_READY_COUNT:-2}" "${CVS_MILVUS_GPU_READY_TIMEOUT_SECONDS:-3600}"
  fi

  # image.all.{repository,tag} live in milvus-values.yaml. Setting them via --set
  # overrides the YAML even when the YAML is already correct and creates two
  # places to update; we only set them in the values file.
  envsubst < milvus-values.yaml | helm upgrade --install milvus milvus/milvus \
    --version 5.0.0 \
    --values -

  # Wait for milvus-querynode to be created by Helm, then verify availability.
  # `kubectl rollout status` exits early once Kubernetes sets the default
  # ProgressDeadlineExceeded condition (600s), even when the caller passed a
  # longer timeout. Waiting on Available gives the fresh GPU image/dependency
  # startup path the timeout requested here and prints diagnostics if it fails.
  until kubectl get deployment milvus-querynode >/dev/null 2>&1; do sleep 5; done
  wait_for_deployment_available milvus-querynode "${CVS_MILVUS_QUERYNODE_TIMEOUT_SECONDS:-7200}"
else
  echo "LanceDB selected; Milvus installation and readiness wait are omitted."
fi

# Create the s3-access-sa K8s secret for presigned URL generation.
# The visual-search API reads AWS credentials from this secret to generate
# presigned S3 URLs for video assets at search time.
echo "Creating s3-access-sa secret for presigned URL generation..."
ROLE_ARN=$(kubectl get sa s3-access-sa -o jsonpath='{.metadata.annotations.eks\.amazonaws\.com/role-arn}' 2>/dev/null || true)
S3_ENDPOINT="https://s3.${AWS_REGION}.amazonaws.com"
kubectl create secret generic s3-access-sa \
  --from-literal=aws_access_key_id="${AWS_ACCESS_KEY_ID}" \
  --from-literal=aws_secret_access_key="${AWS_SECRET_ACCESS_KEY}" \
  --from-literal=aws_session_token="${AWS_SESSION_TOKEN:-}" \
  --from-literal=aws_region="${AWS_REGION}" \
  --from-literal=endpoint_url="${S3_ENDPOINT}" \
  --dry-run=client -o yaml | kubectl apply -f -
echo "s3-access-sa secret created."


openssl req -x509 -nodes -days 365 -newkey rsa:2048 -keyout privateKey.key -out certificate.crt -subj "/C=US/ST=Texas/L=Austin/O=NVIDIA/OU=CVDS/CN=self-signed-tls"
kubectl create secret tls visual-search-tls --key privateKey.key --cert certificate.crt --dry-run=client -o yaml | kubectl apply -f -

kubectl apply -f https://raw.githubusercontent.com/kubernetes/ingress-nginx/controller-v1.6.4/deploy/static/provider/cloud/deploy.yaml
kubectl wait --namespace ingress-nginx --for=condition=Available --timeout=180s deployment/ingress-nginx-controller

# The upstream "cloud" provider manifest creates a Classic ELB with the AWS
# default 60s idle timeout. Long-running ingest requests (e.g. C-Radio batches
# that fan out 6+ bulk_image calls to cradio-v4-nim) routinely exceed 60s of "no
# bytes flowing" on the client<->ELB socket while the backend is GPU-busy. The
# ELB then closes the TCP connection and the client sees
# `RemoteDisconnected('Remote end closed connection without response')`,
# which surfaces in the seeder as a ProxyError. Bump idle timeout to 600s so
# ingest can finish synchronously. AWS Classic ELB allows up to 4000s.
echo "Bumping ingress-nginx ELB idle timeout to 600s..."
kubectl annotate --overwrite svc -n ingress-nginx ingress-nginx-controller \
  service.beta.kubernetes.io/aws-load-balancer-connection-idle-timeout=600

# Probe the admission webhook before creating ingress
echo "Probing ingress-nginx admission webhook readiness..."
echo "Checking webhook pods:"
kubectl get pods -n ingress-nginx -l app.kubernetes.io/component=controller
echo ""
echo "Checking webhook service:"
kubectl get svc -n ingress-nginx ingress-nginx-controller-admission
echo ""
echo "Checking webhook endpoints:"
kubectl get endpoints -n ingress-nginx ingress-nginx-controller-admission
echo ""

# Wait for admission webhook to be fully ready
echo "Waiting for admission webhook to be fully operational..."
kubectl wait --namespace ingress-nginx \
  --for=condition=ready pod \
  --selector=app.kubernetes.io/component=controller \
  --timeout=120s

# Additional buffer for webhook initialization
echo "Giving webhook service 15 seconds to stabilize..."
sleep 15

# Create ingress with retry logic
echo "Creating ingress resource..."
MAX_RETRIES=3
RETRY_COUNT=0
while [ $RETRY_COUNT -lt $MAX_RETRIES ]; do
  if kubectl apply -f ingress/ingress.yaml 2>&1 | tee /tmp/ingress_apply.log; then
    echo "Ingress created successfully"
    break
  else
    RETRY_COUNT=$((RETRY_COUNT + 1))
    echo "Ingress creation failed. Error details:"
    cat /tmp/ingress_apply.log
    if [ $RETRY_COUNT -lt $MAX_RETRIES ]; then
      echo "Retrying in 15s... (attempt $RETRY_COUNT/$MAX_RETRIES)"
      echo "Current webhook status:"
      kubectl get validatingwebhookconfigurations ingress-nginx-admission -o yaml | grep -A 5 "webhooks:"
      sleep 15
    else
      echo "Failed to create ingress after $MAX_RETRIES attempts"
      echo "Final diagnostics:"
      kubectl logs -n ingress-nginx -l app.kubernetes.io/component=controller --tail=50
      exit 1
    fi
  fi
done

./check_ingress_hostname.sh

echo "Performing final health check for all services..."
echo "Will monitor pod status every 2 minutes until all services are ready (no timeout)..."

while true; do
  echo "==================== $(date) ===================="
  echo "Current pod status:"
  kubectl get pods
  echo ""

  PODS_TABLE="$(kubectl get pods --no-headers 2>/dev/null | sed '/^No resources found/d')"

  FAILED_PODS=$(
    printf "%s\n" "$PODS_TABLE" | awk '
      $3 ~ /^(Failed|Error|CrashLoopBackOff|ImagePullBackOff|ErrImagePull|CreateContainerConfigError|CreateContainerError|RunContainerError|ContainerCannotRun|StartError|StartContainerError)$/ {c++}
      END{print c+0}'
  )

  PENDING_PODS=$(
    printf "%s\n" "$PODS_TABLE" | awk '
      $3=="Pending" || $3=="ContainerCreating" {c++}
      END{print c+0}'
  )

  NOT_READY=$(
    printf "%s\n" "$PODS_TABLE" | awk '
      $3=="Running" {
        n=split($2,a,"/");
        if (n!=2 || a[1]!=a[2]) c++
      }
      END{print c+0}'
  )

  if [ "$FAILED_PODS" -gt 0 ]; then
    echo "ERROR: Found $FAILED_PODS failed pods."
    kubectl get pods | awk 'NR==1 || $3 ~ /^(Failed|Error|CrashLoopBackOff|ImagePullBackOff|ErrImagePull|CreateContainerConfigError|CreateContainerError|RunContainerError|ContainerCannotRun|StartError|StartContainerError)$/'
    echo "--- Diagnosing failed pods ---"
    printf "%s\n" "$PODS_TABLE" | awk '$3 ~ /^(Failed|Error|CrashLoopBackOff|ImagePullBackOff|ErrImagePull|CreateContainerConfigError|CreateContainerError|RunContainerError|ContainerCannotRun|StartError|StartContainerError)$/ {print $1}' | while read -r pod; do
      echo ">> kubectl describe pod $pod"
      kubectl describe pod "$pod" | tail -40
    done
    exit 1
  fi

  if [ "$PENDING_PODS" -eq 0 ] && [ "$NOT_READY" -eq 0 ]; then
    echo "SUCCESS: All services are Ready!"
    echo "Final pod status:"
    kubectl get pods
    break
  fi

  echo "Status summary: pending=$PENDING_PODS, not_ready=$NOT_READY, failed=$FAILED_PODS"

  # Print describe output for any pending pods to surface scheduling/PVC errors
  if [ "$PENDING_PODS" -gt 0 ]; then
    echo "--- Diagnosing pending pods ---"
    printf "%s\n" "$PODS_TABLE" | awk '$3=="Pending" || $3=="ContainerCreating" {print $1}' | while read -r pod; do
      echo ">> kubectl describe pod $pod"
      kubectl describe pod "$pod" | tail -30
    done
    echo "--- PVC status ---"
    kubectl get pvc
  fi

  echo "Waiting 2 minutes before next check..."
  echo ""
  sleep 120
done

echo "Deployment completed successfully."
