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

set -e

# Ensure AWS_REGION is set
if [ -z "$AWS_REGION" ]; then
  echo "Error: AWS_REGION is not set"
  exit 1
fi

if [ -z "$CLUSTER_NAME" ]; then
  echo "Error: CLUSTER_NAME is not set"
  exit 1
fi

if [ -z "$S3_BUCKET_NAME" ]; then
  echo "Error: S3_BUCKET_NAME is not set"
  exit 1
fi

if [ "$1" == '-y' ]; then
  echo "Creating EKS cluster $CLUSTER_NAME in $AWS_REGION"
else
  echo "Creating EKS cluster $CLUSTER_NAME in $AWS_REGION, continue?"
  read -p "Press enter to continue"
fi

# CI can omit optional model services; ordinary bring-up keeps them enabled.
COSMOS_REASON_ENABLED="${COSMOS_REASON_ENABLED-true}"
CAPTION_EMBEDDING_ENABLED="${CAPTION_EMBEDDING_ENABLED-true}"
EKS_GPU_INSTANCE_FALLBACKS="${EKS_GPU_INSTANCE_FALLBACKS-false}"
EKS_CAPACITY_RETRY_ENABLED="${EKS_CAPACITY_RETRY_ENABLED-false}"
for flag in COSMOS_REASON_ENABLED CAPTION_EMBEDDING_ENABLED EKS_GPU_INSTANCE_FALLBACKS EKS_CAPACITY_RETRY_ENABLED; do
  if [[ "${!flag}" != "true" && "${!flag}" != "false" ]]; then
    echo "Error: ${flag} must be 'true' or 'false'." >&2
    exit 1
  fi
done

REFINEMENT_LLM_VARIANT="${REFINEMENT_LLM_VARIANT-qwen}"
case "${REFINEMENT_LLM_VARIANT}" in
  qwen) ;;
  cr3-nano)
    if [[ "${COSMOS_REASON_VARIANT:-nano}" != "nano" ]]; then
      echo "Error: REFINEMENT_LLM_VARIANT=cr3-nano requires COSMOS_REASON_VARIANT=nano." >&2
      exit 1
    fi
    ;;
  *)
    echo "Error: REFINEMENT_LLM_VARIANT must be 'qwen' or 'cr3-nano'." >&2
    exit 1
    ;;
esac

CAPTION_EMBED_PROVIDER="${CAPTION_EMBED_PROVIDER:-nemotron3}"
EKS_CAPTION_GPU_PROFILE="${EKS_CAPTION_GPU_PROFILE-l40s}"
case "${EKS_CAPTION_GPU_PROFILE}" in
  l40s|nemotron-l40s) ;;
  *) echo "Error: EKS_CAPTION_GPU_PROFILE must be 'l40s' or 'nemotron-l40s'." >&2; exit 1 ;;
esac
if [[ "${CAPTION_EMBEDDING_ENABLED}" == "true" && "${EKS_CAPTION_GPU_PROFILE}" == "nemotron-l40s" ]]; then
  if [[ "${EKS_GPU_INSTANCE_FALLBACKS}" != "true" || "${CAPTION_EMBED_PROVIDER}" != "nemotron3" ]]; then
    echo "Error: nemotron-l40s requires EKS_GPU_INSTANCE_FALLBACKS=true and CAPTION_EMBED_PROVIDER=nemotron3." >&2
    exit 1
  fi
fi

# Keep local eksctl zone discovery unless CI/operator explicitly supplies zones.
# Supplying more eligible zones lets managed node groups try more capacity pools.
if [ "${EKS_AVAILABILITY_ZONES+x}" = "x" ]; then
  EKS_AVAILABILITY_ZONES_JSON=$(python3 - "${AWS_REGION}" "${EKS_AVAILABILITY_ZONES}" <<'PY_ZONES'
import json
import re
import sys

region, supplied = sys.argv[1:]
zones = [zone.strip() for zone in supplied.split(",")]
if (
    len(zones) < 2
    or len(set(zones)) != len(zones)
    or any(not re.fullmatch(re.escape(region) + r"[a-z]", zone) for zone in zones)
):
    sys.exit(
        "Error: EKS_AVAILABILITY_ZONES must contain at least two distinct "
        "comma-separated Availability Zone names in AWS_REGION."
    )
print(json.dumps(zones))
PY_ZONES
  )
fi

source ./vector_database.sh


envsubst < cvs.yaml > cvs-rendered.yaml
if [ "${EKS_AVAILABILITY_ZONES+x}" = "x" ]; then
  printf '\navailabilityZones: %s\n' "${EKS_AVAILABILITY_ZONES_JSON}" >> cvs-rendered.yaml
  echo "Using explicit Availability Zones: ${EKS_AVAILABILITY_ZONES_JSON}"
fi

if [[ "$VECTOR_DB_BACKEND" == "lancedb" ]]; then
  sed -i '/# milvus-gpu-pool: begin/,/# milvus-gpu-pool: end/d' cvs-rendered.yaml
  sed -i '/# milvus-query-pool: begin/,/# milvus-query-pool: end/d' cvs-rendered.yaml
fi

# Use Helm's effective values rather than the visual-search chart's standalone
# defaults. Qwen needs a pool only when refinement uses Qwen; the two other
# optional pools follow their explicit deployment flags.
REFINEMENT_HELM_ARGS=(
  "${VECTOR_DATABASE_HELM_ARGS[@]}"
  --values values.yaml
  # This render only detects whether refinement GPU pools are needed, but the
  # worker template still validates its fail-closed media policy. Use the same
  # bucket-scoped allowlist that k8s_up.sh supplies when it deploys the chart.
  --set-string "refinement.media.s3Allowlist=s3://${S3_BUCKET_NAME}/"
)
if [ "${REFINEMENT_ENABLED+x}" = "x" ]; then
  if [[ "${REFINEMENT_ENABLED}" != "true" && "${REFINEMENT_ENABLED}" != "false" ]]; then
    echo "Error: REFINEMENT_ENABLED must be 'true' or 'false'." >&2
    exit 1
  fi
  REFINEMENT_HELM_ARGS+=(--set "refinement.enabled=${REFINEMENT_ENABLED}")
fi
REFINEMENT_MANIFEST=$(helm template visual-search ./visual-search \
  "${CDS_IMAGE_ARGS[@]}" "${REFINEMENT_HELM_ARGS[@]}" \
  --show-only templates/refinement-worker-deployment.yaml)
if grep -q '^kind: Deployment$' <<< "${REFINEMENT_MANIFEST}" && [[ "${COSMOS_REASON_ENABLED}" != "true" ]]; then
  echo "Error: refinement requires COSMOS_REASON_ENABLED=true." >&2
  exit 1
fi
if grep -q '^kind: Deployment$' <<< "${REFINEMENT_MANIFEST}" && [[ "${REFINEMENT_LLM_VARIANT}" == "qwen" ]]; then
  echo "Refinement is enabled; including the Qwen refinement GPU pool."
else
  echo "Qwen is not required (refinement disabled or CR3 Nano fallback selected); omitting its GPU pool."
  sed -i '/# refinement-pool: begin/,/# refinement-pool: end/d' cvs-rendered.yaml
fi

if [[ "${COSMOS_REASON_ENABLED}" == "false" ]]; then
  echo "Cosmos Reason is disabled; omitting its GPU pool."
  sed -i '/# cosmos-reason-pool: begin/,/# cosmos-reason-pool: end/d' cvs-rendered.yaml
fi
if [[ "${CAPTION_EMBEDDING_ENABLED}" == "false" ]]; then
  echo "Caption embeddings are disabled; omitting their GPU pool."
  sed -i '/# caption-embedding-pool: begin/,/# caption-embedding-pool: end/d' cvs-rendered.yaml
fi

CAPACITY_HELPER="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/eks_capacity.py"
if [[ "${EKS_GPU_INSTANCE_FALLBACKS}" == "true" ]]; then
  python3 "${CAPACITY_HELPER}" render --config cvs-rendered.yaml \
    --caption-gpu-profile "${EKS_CAPTION_GPU_PROFILE}"
fi

# Admission only reads other clusters. Their owning pipeline's teardown is
# responsible for deletion; age never proves that an accuracy job has finished.
# Keep this wait ahead of both create paths, within the CI job's time budget.

# CI owns a new cluster per pipeline. Its bounded create/retry path refuses
# pre-existing or partial clusters and never runs the legacy orphan cleanup.
if [[ "${EKS_CAPACITY_RETRY_ENABLED}" == "true" ]]; then
  python3 "${CAPACITY_HELPER}" create --config cvs-rendered.yaml \
    --cluster "${CLUSTER_NAME}" --region "${AWS_REGION}"
  aws eks update-kubeconfig --name "${CLUSTER_NAME}" --region "${AWS_REGION}"
  exit 0
fi

# Check if cluster already exists or if there are orphaned CloudFormation stacks
echo "Checking for existing cluster or orphaned CloudFormation stacks..."
if eksctl get cluster --name "$CLUSTER_NAME" --region "$AWS_REGION" >/dev/null 2>&1; then
  echo "Cluster $CLUSTER_NAME already exists, skipping creation"
else
  # Check for orphaned CloudFormation stacks
  CLUSTER_STACK_NAME="eksctl-${CLUSTER_NAME}-cluster"
  if aws cloudformation describe-stacks --region "$AWS_REGION" --stack-name "$CLUSTER_STACK_NAME" >/dev/null 2>&1; then
    echo "Found orphaned CloudFormation stack for cluster $CLUSTER_NAME, cleaning up..."

    # eksctl cannot delete an orphaned stack after its EKS control plane has
    # already disappeared: it exits when EKS DescribeCluster returns 404.
    # Delete the remaining stack directly and wait until CloudFormation has
    # released its name before asking eksctl to recreate it.
    STACK_STATUS=$(aws cloudformation describe-stacks \
      --region "$AWS_REGION" \
      --stack-name "$CLUSTER_STACK_NAME" \
      --query 'Stacks[0].StackStatus' \
      --output text)
    CLUSTER_STACK_REF="$CLUSTER_STACK_NAME"
    if [ "$STACK_STATUS" != "DELETE_IN_PROGRESS" ]; then
      STACK_PROTECTED=$(aws cloudformation describe-stacks \
        --region "$AWS_REGION" \
        --stack-name "$CLUSTER_STACK_NAME" \
        --query 'Stacks[0].EnableTerminationProtection' \
        --output text)
      if [ "$STACK_PROTECTED" == "True" ]; then
        echo "Existing stack has termination protection enabled: $CLUSTER_STACK_NAME" >&2
        exit 1
      fi
      aws cloudformation delete-stack \
        --region "$AWS_REGION" \
        --stack-name "$CLUSTER_STACK_REF"
    fi

    if ! aws cloudformation wait stack-delete-complete \
      --region "$AWS_REGION" \
      --stack-name "$CLUSTER_STACK_REF"; then
      echo "Error: failed to delete orphaned CloudFormation stack $CLUSTER_STACK_NAME" >&2
      aws cloudformation describe-stacks \
        --region "$AWS_REGION" \
        --stack-name "$CLUSTER_STACK_NAME" \
        --query 'Stacks[0].[StackStatus,StackStatusReason]' \
        --output text >&2 || true
      exit 1
    fi

    echo "Cleanup completed, proceeding with cluster creation..."
  fi
  
  # CI can allow more time for GPU capacity; retain eksctl's usual local default.
  echo "Cluster provisioning wait timeout: ${EKSCTL_CREATE_TIMEOUT:-25m} per operation"
  eksctl create cluster -f cvs-rendered.yaml --timeout "${EKSCTL_CREATE_TIMEOUT:-25m}"
fi

# Function to check cluster status
check_cluster() {
  eksctl get cluster --name $CLUSTER_NAME --region $AWS_REGION | grep "ACTIVE"
}

# Poll until cluster is ready
echo "Waiting for cluster to become active..."
while ! check_cluster; do
  sleep 30
  echo "Still waiting..."
done

# Update kubeconfig to point to the new cluster
aws eks update-kubeconfig --name $CLUSTER_NAME --region $AWS_REGION
