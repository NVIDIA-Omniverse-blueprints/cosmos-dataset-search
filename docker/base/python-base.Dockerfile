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

#
# Python Base Dockerfile — multi-stage build
#
# The native uv builder installs the frozen dependency project into
# /app/.venv. The runtime uses the same Ubuntu/Python paths and copies only
# the venv. Neither uv nor pip is installed in that environment.

# =========================================================================
# Build stages: export the lock, then install target-platform wheels
# =========================================================================
# Install the frozen project on the build host, selecting TARGETARCH wheels.
# Check every host ELF library before copying the venv to the target runtime.
FROM --platform=$BUILDPLATFORM ghcr.io/astral-sh/uv:0.13.4@sha256:9f130421e930bfbdc563c00740466603f8723158e90297d07957c2294640262b AS uv-tool

FROM --platform=$BUILDPLATFORM ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391 AS builder
ARG TARGETARCH

# The frozen CUDA 11.8 torch/torchvision wheels are Linux x86_64-only.
# Reject unsupported targets before installing tools or resolving dependencies.
RUN case "$TARGETARCH" in \
      amd64) ;; \
      *) echo "Dataset Search requires TARGETARCH=amd64: the pinned CUDA PyTorch wheels do not support $TARGETARCH" >&2; exit 1 ;; \
    esac

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_CACHE_DIR=/tmp/uv-cache

# Build-time system dependencies: include python toolchain + build tools
# needed for any locked dependencies that build from source.
# Apply all available distribution updates in both build and runtime stages.
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 \
    python3.12-venv \
    python3.12-dev \
    python3-pip \
    build-essential \
    curl \
    git \
    && apt-get upgrade -y \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.12 1

# Create user first
RUN groupadd -r appuser && useradd -r -g appuser -m appuser

# Create /app directory owned by appuser
RUN mkdir -p /app && chown appuser:appuser /app

WORKDIR /app
USER appuser

COPY --chown=appuser:appuser pyproject.toml uv.lock README.md ./

# Install the locked backend dependencies without optional client/test extras.
COPY --from=uv-tool /uv /usr/local/bin/uv
RUN python3.12 -m venv --without-pip /app/.venv \
    && uv sync --frozen --no-cache --no-install-project --python /usr/bin/python3.12 \
       --python-platform x86_64-unknown-linux-gnu --index-strategy unsafe-best-match

# Preserve project metadata and console entry points. The source is layered on
# at /app/src by the service image; editable installation points to that path.
RUN mkdir -p /app/src \
    && uv pip install --python /app/.venv/bin/python --no-deps --editable /app

COPY docker/base/verify_target_arch.py /tmp/verify_target_arch.py
RUN python3.12 /tmp/verify_target_arch.py /app/.venv "$TARGETARCH"

# =========================================================================
# Runtime stage: minimal layer with the venv but no uv binary
# =========================================================================
FROM ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# Runtime system dependencies: no build-essential, no curl/git/git-lfs, no uv.
# Keeping ffmpeg + libmagic1 because Python packages may shell out to them.
# Apply all available distribution updates, including media-library fixes.
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 \
    python3.12-venv \
    ffmpeg \
    libmagic1 \
    && apt-get upgrade -y \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.12 1

# Create user first
RUN groupadd -r appuser && useradd -r -g appuser -m appuser

# Create /app directory owned by appuser
RUN mkdir -p /app && chown appuser:appuser /app

WORKDIR /app
USER appuser

# Copy the resolved venv from the builder stage. Both stages share the same
# Ubuntu base + python3.12 install path, so the venv's interpreter symlinks
# resolve correctly here.
COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv

# Copy project metadata files for runtime introspection (importlib.metadata,
# version queries, etc.). These do not include src/ — application code is
# layered on by docker/services/<service>.Dockerfile.
COPY --chown=appuser:appuser pyproject.toml uv.lock README.md ./

ENV PATH="/app/.venv/bin:$PATH"

RUN --mount=type=bind,from=builder,source=/usr/share/python-wheels,target=/tmp/python-wheels \
    python -c "import glob,sys,runpy; sys.path.insert(0,glob.glob('/tmp/python-wheels/pip-*.whl')[0]); runpy.run_module('pip',run_name='__main__')" check

RUN python --version && python -c "import sys; print(sys.executable)"
