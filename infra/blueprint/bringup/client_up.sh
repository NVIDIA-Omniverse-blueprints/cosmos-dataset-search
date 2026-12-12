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

## Cosmos Video Search (CVS)

# Resolve the directory of this script:
# Push into the script directory so that all relative paths work:
# Ensure we pop back to the original directory on exit or error:
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
pushd "${SCRIPT_DIR}" > /dev/null || exit
trap 'popd > /dev/null' EXIT


VS_API=$(docker exec cds-deployment bash -c "kubectl get ingress simple-ingress -o jsonpath='{.status.loadBalancer.ingress[0].hostname}'")

### Install CDS CLI from packaged source
source ./install_cds_cli.sh

### Activate virtual environment (created by install_cds_cli.sh)
PACKAGED_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
if [ -f "${PACKAGED_ROOT}/.venv/bin/activate" ]; then
    echo "Activating virtual environment..."
    source "${PACKAGED_ROOT}/.venv/bin/activate"
else
    echo "ERROR: Virtual environment not found at ${PACKAGED_ROOT}/.venv"
    exit 1
fi

# Configure the CDS CLI
echo "Configuring CDS CLI..."

# Create config directory if it doesn't exist
mkdir -p ~/.config/cds

# Write config (overwrites existing to avoid duplicates)
cat << EOF > ~/.config/cds/config
[default]
api_endpoint = https://$VS_API/api
EOF

### Validate the server is up and running by querying that the cosmos_video_search_milvus pipeline is available.
echo "Pipelines:"
cds pipelines list | grep 'cosmos_video_search_milvus'

echo CVDS blueprint running at $CLUSTER_NAME. Installation complete.
