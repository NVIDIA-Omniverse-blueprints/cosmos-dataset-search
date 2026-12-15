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

# Install CDS CLI from packaged source

echo "Installing CDS CLI from source..."

# Use BASH_SOURCE to get correct path when sourced (not executed)
SCRIPT_PATH="${BASH_SOURCE[0]:-$0}"
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
PACKAGED_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

echo "Script directory: $SCRIPT_DIR"
echo "Package root: $PACKAGED_ROOT"

cd "$PACKAGED_ROOT" || { echo "ERROR: Cannot cd to $PACKAGED_ROOT"; exit 1; }

echo "Working directory: $(pwd)"
echo "Checking for pyproject.toml..."
ls -la pyproject.toml || (echo "ERROR: pyproject.toml not found!" && exit 1)

# Install uv if not already installed
if ! command -v uv >/dev/null 2>&1; then
    echo "Installing uv (Python packaging tool)..."
    # Use uv's official installer to avoid pip hash mismatch issues
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

# Match pyproject.toml's Python floor. uv can provision Python 3.12 when the
# setup image only provides Python 3.10. Recreate older client environments.
if ! .venv/bin/python -c 'import sys; sys.exit(sys.version_info < (3, 12))' 2>/dev/null; then
    echo "Creating virtual environment with Python 3.12..."
    uv venv .venv --python 3.12 --clear || {
        echo "ERROR: Failed to create the CDS Python 3.12 environment"
        exit 1
    }
fi

# Activate virtual environment
source .venv/bin/activate || exit 1

# Install CDS CLI with client dependencies
echo "Installing CDS CLI with client dependencies..."
uv pip install --python "${PACKAGED_ROOT}/.venv/bin/python" -e ".[client]" --index-strategy unsafe-best-match || {
    echo "ERROR: CDS CLI dependency installation failed"
    exit 1
}

# Verify installation
if [ -x "${PACKAGED_ROOT}/.venv/bin/cds" ]; then
    echo "CDS CLI installed successfully!"
    "${PACKAGED_ROOT}/.venv/bin/cds" --version || echo "CDS version check skipped"
else
    echo "CDS CLI installation failed"
    exit 1
fi

### Create the config directory and migrate old vius config if exists
mkdir -p ~/.config/cds
if [ -f ~/.config/vius/config ]; then
    echo "Migrating old vius config to cds config..."
    cp ~/.config/vius/config ~/.config/cds/config
fi
