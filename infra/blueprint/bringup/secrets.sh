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

if [ -n "${NGC_API_KEY:-}" ]; then
    kubectl create secret generic ngc-api --from-literal=NGC_API_KEY="$NGC_API_KEY" \
      --dry-run=client -o yaml | kubectl apply -f -
fi

# Secrets key
# First check if the secret already exists
if kubectl get secret secret-encryption-key > /dev/null 2>&1; then
    echo "Secret already exists, keeping existing SECRETS_ENCRYPTION_KEY"
else
    # Only generate new key if secret doesn't exist and env var isn't set
    if [ -z "${SECRETS_ENCRYPTION_KEY:-}" ]; then
        echo "SECRETS_ENCRYPTION_KEY is not set."
	echo "Generating new SECRETS_ENCRYPTION_KEY using command: 'python3 generate_secret_key.py'"
        export SECRETS_ENCRYPTION_KEY=$(python3 generate_secret_key.py | grep "export" | cut -d"'" -f2)
    fi

    echo "Creating new secret with SECRETS_ENCRYPTION_KEY"
    kubectl create secret generic secret-encryption-key \
            --from-literal=SECRETS_ENCRYPTION_KEY="${SECRETS_ENCRYPTION_KEY:-}"
fi
