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

set -euo pipefail

echo "=== Verifying CE1 OSS Deployment ==="
selector="app.kubernetes.io/name=cosmos-embed,app.kubernetes.io/instance=cosmos-embed"

# Check if cosmos-embed pod is running
echo "1. Checking pod status..."
kubectl get pods -l "$selector"

# Wait for pod to be ready if not already
echo "2. Waiting for cosmos-embed to be ready..."
kubectl wait --for=condition=ready pod -l "$selector" --timeout=600s

# Get service information
echo "3. Getting service information..."
COSMOS_SERVICE=$(kubectl get service -l "$selector" -o jsonpath='{.items[0].metadata.name}')
echo "Service name: $COSMOS_SERVICE"

# Test health endpoint using port-forward
echo "4. Testing health endpoints..."
kubectl port-forward "service/$COSMOS_SERVICE" 8090:8000 &
PF_PID=$!
trap 'kill "$PF_PID" 2>/dev/null || true' EXIT

# Health check
echo "Testing health endpoints..."
curl -fsS --retry 10 --retry-connrefused --retry-delay 1 http://localhost:8090/v1/health/ready
kill -0 "$PF_PID"
curl -fsS http://localhost:8090/v1/health/live

# Test text embedding
echo "5. Testing text embedding..."
curl -fsS -X POST http://localhost:8090/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{
    "input": ["The quick brown fox jumps over the lazy dog"],
    "request_type": "query",
    "encoding_format": "float",
    "model": "nvidia/cosmos-embed1"
  }' | jq -e '.data[0].embedding | type == "array" and length == 256'

echo "=== Verification Complete ==="
echo "Cosmos-embed service: $COSMOS_SERVICE"
echo "Access via: kubectl port-forward service/$COSMOS_SERVICE 8090:8000"

# Show service details
echo "=== Service Details ==="
kubectl describe service "$COSMOS_SERVICE"
