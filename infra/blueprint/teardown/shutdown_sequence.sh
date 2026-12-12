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

# Resolve the directory of this script:
# Push into the script directory so that all relative paths work:
# Ensure we pop back to the original directory on exit or error:
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
pushd "${SCRIPT_DIR}" > /dev/null || exit
trap 'popd > /dev/null' EXIT

### Check required environment variables
if [ -z "$CLUSTER_NAME" ] || [ -z "$AWS_REGION" ] || [ -z "$S3_BUCKET_NAME" ]; then
  echo "Error: Required environment variables not set"
  echo "Please ensure CLUSTER_NAME, AWS_REGION, and S3_BUCKET_NAME are set"
  exit 1
fi

# Skip if -y
if [ "$1" == "-y" ]; then
  echo "Skipping confirmation prompts..."
else
  read -p "Do you want to delete all cluster resources including instances, persistent volumes and S3 bucket? Press enter to continue."
fi

###################### Graceful Application Shutdown ######################
aws eks update-kubeconfig --region "$AWS_REGION" --name "$CLUSTER_NAME"

echo "Gracefully shutting down applications..."

# Delete ingress first to prevent orphaned load balancers
kubectl delete ingress simple-ingress || true

# Delete Helm releases (cleans up services/load balancers properly)
echo "Uninstalling Helm releases..."
helm uninstall visual-search || true
helm uninstall qwen-refinement || true
helm uninstall cosmos-reason || true
helm uninstall caption-embedding-nim || true
helm uninstall cradio-v4-nim || true
helm uninstall cosmos-embed || true
helm uninstall metadata-db || true
# Remove an installed Milvus release regardless of the current configuration.
# This is the explicitly destructive full-cluster teardown path.
if helm status milvus >/dev/null 2>&1; then
  helm uninstall milvus || true
fi

# Force delete any remaining pods to speed up node drainage
echo "Force deleting remaining pods..."
kubectl delete pods --all --grace-period=0 --force || true

# Delete PVCs while cluster is still running (faster than post-cluster cleanup).
# Includes retained LanceDB claims: back up before this full-cluster teardown.
echo "Deleting PVCs while cluster is available..."
kubectl delete pvc --all --timeout=60s || true

# Wait for load balancers to clean up (prevents orphaned ELBs)
echo "Waiting for load balancer cleanup..."
sleep 30


###################### VPC CNI Delete ######################
aws eks delete-addon \
  --cluster-name "$CLUSTER_NAME" \
  --addon-name vpc-cni \
  --region "$AWS_REGION"

###################### Disable CloudFormation Termination Protection ######################
# eksctl 0.218.0+ enables termination protection by default on CFN stacks
echo "Disabling CloudFormation termination protection on eksctl stacks..."
EKSCTL_STACKS=$(aws cloudformation list-stacks \
  --region "$AWS_REGION" \
  --stack-status-filter CREATE_COMPLETE UPDATE_COMPLETE \
  --query "StackSummaries[?starts_with(StackName, 'eksctl-${CLUSTER_NAME}')].StackName" \
  --output text 2>/dev/null || true)

for stack in $EKSCTL_STACKS; do
  echo "  Disabling termination protection on: $stack"
  aws cloudformation update-termination-protection \
    --no-enable-termination-protection \
    --stack-name "$stack" \
    --region "$AWS_REGION" 2>/dev/null || true
done

###################### Delete Cluster ######################
echo "Deleting EKS cluster $CLUSTER_NAME in region $AWS_REGION..."
eksctl delete cluster \
  --region="$AWS_REGION" \
  --name="$CLUSTER_NAME" \
  --force \
  --wait=true

###################### Delete PVC ######################
echo "Deleting Dynamic Persistent Volumes in cluster $CLUSTER_NAME in region $AWS_REGION..."

# Define the tag key and value
TAG_KEY="KubernetesCluster"
TAG_VALUE="$CLUSTER_NAME"

# Find volumes that match the tag key and value
VOLUME_IDS=$(aws ec2 describe-volumes \
    --query "Volumes[?Tags[?Key=='$TAG_KEY' && Value=='$TAG_VALUE']].VolumeId" \
    --output text)

# Check if any volumes were found
if [ -z "$VOLUME_IDS" ]; then
    echo "No volumes found with tag $TAG_KEY:$TAG_VALUE."
else
    # Loop through the volume IDs and delete each one
    for VOLUME_ID in $VOLUME_IDS; do
        echo "Deleting volume: $VOLUME_ID"
        aws ec2 delete-volume --volume-id "$VOLUME_ID"
        if [ $? -eq 0 ]; then
            echo "Deleted volume: $VOLUME_ID successfully."
        else
            echo "Failed to delete volume: $VOLUME_ID"
        fi
    done
fi

###################### Delete S3 ######################
echo "Deleting S3 bucket: $S3_BUCKET_NAME in region $AWS_REGION..."

# Handle versioned buckets: delete all versions and delete markers first
echo "Removing all object versions from bucket..."
aws s3api list-object-versions --bucket "$S3_BUCKET_NAME" --output json 2>/dev/null | \
  python3 -c "
import sys, json
try:
    data = json.load(sys.stdin)
    versions = data.get('Versions', [])
    markers = data.get('DeleteMarkers', [])
    if versions or markers:
        delete_list = []
        for v in versions:
            delete_list.append({'Key': v['Key'], 'VersionId': v['VersionId']})
        for m in markers:
            delete_list.append({'Key': m['Key'], 'VersionId': m['VersionId']})
        print(json.dumps({'Objects': delete_list, 'Quiet': True}))
except:
    pass
" | xargs -I {} aws s3api delete-objects --bucket "$S3_BUCKET_NAME" --delete '{}' 2>/dev/null || true

# Now remove the bucket (suppress verbose per-file output)
aws s3 rb "s3://$S3_BUCKET_NAME" --force >/dev/null 2>&1 || true

echo "Checking if the bucket was deleted..."
IS_BUCKET_EXISTS=$(aws s3 ls "s3://$S3_BUCKET_NAME" 2>&1)

if echo "$IS_BUCKET_EXISTS" | grep -q "NoSuchBucket"; then
  echo "Bucket '$S3_BUCKET_NAME' is deleted."
elif echo "$IS_BUCKET_EXISTS" | grep -q "ExpiredToken"; then
  echo "Bucket check failed. Please try again."
else
  echo "Bucket '$S3_BUCKET_NAME' still exists. This is unexpected."
fi

###################### Delete per-cluster IAM policy ######################
# s3_up.sh creates `EKS-S3AccessPolicy-<cluster>` for the in-cluster
# `s3-access-sa` IRSA service account. eksctl delete cluster removes the
# service-account-bound role but leaves the policy behind, which leaks
# across CI runs. Detach + delete it here.
POLICY_NAME="EKS-S3AccessPolicy-$CLUSTER_NAME"
POLICY_ARN=$(aws iam list-policies --scope Local --query "Policies[?PolicyName=='$POLICY_NAME'].Arn" --output text 2>/dev/null || true)
if [ -n "$POLICY_ARN" ] && [ "$POLICY_ARN" != "None" ]; then
  echo "Deleting IAM policy $POLICY_NAME..."
  ATTACHED_ROLES=$(aws iam list-entities-for-policy --policy-arn "$POLICY_ARN" --query "PolicyRoles[].RoleName" --output text 2>/dev/null || true)
  for ROLE in $ATTACHED_ROLES; do
    echo "  detaching from role: $ROLE"
    aws iam detach-role-policy --role-name "$ROLE" --policy-arn "$POLICY_ARN" 2>/dev/null || true
  done
  aws iam delete-policy --policy-arn "$POLICY_ARN" 2>/dev/null && echo "  Deleted policy $POLICY_NAME." || echo "  Failed to delete policy $POLICY_NAME (may already be gone)."
else
  echo "IAM policy $POLICY_NAME not found, skipping."
fi

###################### Delete EIP ######################
EIP=$(aws ec2 describe-addresses \
  --filters "Name=tag:Name,Values=eksctl-${CLUSTER_NAME}/NATIP" \
  --query 'Addresses[*].AllocationId' \
  --output text --region "$AWS_REGION")
NAT=$(aws ec2 describe-nat-gateways \
  --region "$AWS_REGION" \
  --query 'NatGateways[?contains(NatGatewayAddresses[].AllocationId, `${EIP}`)].NatGatewayId' \
  --output text)

if [ -n "$NAT" ]; then
  aws ec2 delete-nat-gateway \
    --nat-gateway-id "${NAT}" \
    --region "$AWS_REGION"
fi

aws ec2 release-address \
  --allocation-id "${EIP}" \
  --region "$AWS_REGION" || true

###################### Delete Cluster A Second Time ######################
# This releases control plane ENIs that block VPC cleanup
echo "Deleting cluster again (releases control plane resources)..."
eksctl delete cluster \
  --region="$AWS_REGION" \
  --name="$CLUSTER_NAME" \
  --force \
  --wait=true

###################### Delete VPC ######################
# Run AFTER second eksctl delete so ENIs are released
source ./delete_vpc.sh
delete_vpc
