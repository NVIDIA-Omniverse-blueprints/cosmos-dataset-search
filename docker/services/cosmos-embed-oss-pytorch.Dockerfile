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

# CE1 uses its release-validated dependency lock independently of the EA API.
# uv stays in the builder; the final image contains no EA venv layer.
# Install the frozen project on the build host, selecting TARGETARCH wheels.
# Check every host ELF library before copying the venv to the target runtime.
FROM --platform=$BUILDPLATFORM ghcr.io/astral-sh/uv:0.13.4@sha256:9f130421e930bfbdc563c00740466603f8723158e90297d07957c2294640262b AS uv-tool

FROM --platform=$BUILDPLATFORM ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391 AS builder
ARG TARGETARCH

ENV DEBIAN_FRONTEND=noninteractive \
    UV_CACHE_DIR=/tmp/uv-cache
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3.12-venv python3.12-dev python3-pip build-essential \
    && apt-get upgrade -y \
    && dpkg --compare-versions "$(dpkg-query -W -f='${Version}' libssl3t64)" ge 3.0.13-0ubuntu3.16 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY docker/services/cosmos-embed-oss/pyproject.toml docker/services/cosmos-embed-oss/uv.lock docker/services/cosmos-embed-oss/README.md ./
COPY --from=uv-tool /uv /usr/local/bin/uv
RUN case "$TARGETARCH" in \
      amd64) target_platform=x86_64-unknown-linux-gnu ;; \
      arm64) target_platform=aarch64-unknown-linux-gnu ;; \
      *) echo "Unsupported TARGETARCH: $TARGETARCH" >&2; exit 1 ;; \
    esac \
    && python3.12 -m venv --without-pip /app/.venv \
    && uv sync --frozen --no-cache --no-install-project --python /usr/bin/python3.12 \
       --python-platform "$target_platform" --index-strategy unsafe-best-match --extra gpu-media

COPY docker/services/cosmos-embed-oss/verify_target_arch.py /tmp/verify_target_arch.py
RUN python3.12 /tmp/verify_target_arch.py /app/.venv "$TARGETARCH"

# Build the ABI-compatible demuxer on the target architecture. Network input is
# deliberately excluded: the service downloads and validates media first.
FROM ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391 AS ffmpeg-builder
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates curl xz-utils zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /build
RUN curl --fail --location --retry 3 https://ffmpeg.org/releases/ffmpeg-9.1.tar.xz -o ffmpeg.tar.xz \
    && echo "1a4d394ae63d190a526cd052eb4415c156b5c5e2df37efab41a7de0b8fde2433  ffmpeg.tar.xz" | sha256sum -c - \
    && tar -xf ffmpeg.tar.xz \
    && cd ffmpeg-9.1 \
    && grep -q MAX_RTSP_REDIRECTS libavformat/rtsp.c \
    && ./configure --prefix=/opt/cosmos-ffmpeg --enable-shared --disable-static \
       --disable-gpl --disable-nonfree --enable-pic --disable-autodetect \
       --disable-x86asm --disable-everything --disable-programs --disable-doc \
       --disable-encoders --disable-decoders --disable-hwaccels \
       --disable-swresample --disable-swscale --disable-avfilter --disable-avdevice \
       --enable-avformat --enable-avcodec --enable-avutil \
       --enable-demuxers --enable-muxers --enable-parsers --enable-bsfs \
       --disable-network --disable-protocols --enable-protocol=file,pipe \
    && make -j8 \
    && make install-libs \
    && mkdir -p /opt/cosmos-ffmpeg/share/licenses \
    && cp COPYING.LGPLv2.1 LICENSE.md /opt/cosmos-ffmpeg/share/licenses/

FROM ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391 AS runtime

ENV COSMOS_EMBED_DIM=256 \
    COSMOS_EMBED_BACKEND=pytorch \
    COSMOS_EMBED_ALLOW_HF_DOWNLOAD=false \
    COSMOS_EMBED_GPU_FRAMES=true \
    COSMOS_EMBED_GPU_VIDEO=true \
    COSMOS_EMBED_HF_MODEL_ID=nvidia/Cosmos-Embed1-224p \
    COSMOS_EMBED_LOCAL_FILES_ONLY=true \
    COSMOS_EMBED_MAX_MEDIA_BYTES=100663296 \
    COSMOS_EMBED_MAX_BATCH_SIZE=64 \
    COSMOS_EMBED_MODEL=nvidia/cosmos-embed1 \
    COSMOS_EMBED_MODEL_PATH=/models/cosmos-embed1 \
    COSMOS_EMBED_MODEL_VARIANT=224p \
    COSMOS_EMBED_PREPARATION_WORKERS=8 \
    COSMOS_EMBED_SDPA=true \
    COSMOS_EMBED_SERVICE_VERSION=1.2.0 \
    COSMOS_EMBED_TMP_DIR=/tmp/ram \
    COSMOS_EMBED_TORCH_COMPILE=true \
    COSMOS_EMBED_MEDIA_DOWNLOAD_TIMEOUT_SECONDS=300 \
    HF_HOME=/home/appuser/.cache/huggingface \
    NIM_HTTP_API_PORT=8000 \
    NIM_HTTP_HOST=0.0.0.0 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,video \
    PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DEBIAN_FRONTEND=noninteractive \
    PATH=/app/.venv/bin:$PATH

# Torch Inductor/Triton compile the visual encoder at startup. Keep the host
# compilers and Python headers required by that default CUDA inference path.
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3.12-venv python3.12-dev gcc g++ ffmpeg libmagic1 ca-certificates openssl libssl3t64 \
    && apt-get upgrade -y \
    && dpkg --compare-versions "$(dpkg-query -W -f='${Version}' openssl)" ge 3.0.13-0ubuntu3.16 \
    && dpkg --compare-versions "$(dpkg-query -W -f='${Version}' libssl3t64)" ge 3.0.13-0ubuntu3.16 \
    && rm -rf /var/lib/apt/lists/*
RUN groupadd --system --gid 999 appuser \
    && useradd --system --uid 999 --gid 999 --create-home appuser \
    && mkdir -p /app /home/appuser/.cache/huggingface \
    && chown -R appuser:appuser /app /home/appuser/.cache/huggingface

WORKDIR /app
COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv
COPY --from=ffmpeg-builder /opt/cosmos-ffmpeg /opt/cosmos-ffmpeg
COPY docker/services/cosmos-embed-oss/install_ffmpeg.py /tmp/install_ffmpeg.py
RUN echo /opt/cosmos-ffmpeg/lib > /etc/ld.so.conf.d/cosmos-ffmpeg.conf \
    && ldconfig \
    && /app/.venv/bin/python /tmp/install_ffmpeg.py \
    && rm /tmp/install_ffmpeg.py
COPY --chown=appuser:appuser docker/services/cosmos-embed-oss/pyproject.toml docker/services/cosmos-embed-oss/uv.lock docker/services/cosmos-embed-oss/README.md ./
COPY --chown=appuser:appuser src/__init__.py /app/src/__init__.py
COPY --chown=appuser:appuser src/cosmos_embed_oss /app/src/cosmos_embed_oss
COPY --chown=appuser:appuser LICENSE /app/LICENSE
COPY --chown=appuser:appuser OSS_SOURCES.txt ACKNOWLEDGEMENTS.txt cosmos_visual_search_service_oss.tar.gz /app/
COPY --chown=appuser:appuser docker/services/cosmos-embed-oss/tests /app/runtime-tests
USER appuser
RUN test -s /app/ACKNOWLEDGEMENTS.txt \
    && ! grep -q '^oid sha256:' /app/ACKNOWLEDGEMENTS.txt \
    && gzip -t /app/cosmos_visual_search_service_oss.tar.gz \
    && python -c "import tarfile; archive = tarfile.open('/app/cosmos_visual_search_service_oss.tar.gz', 'r:gz'); assert archive.getmembers(), 'Source archive is empty'; archive.close()"

RUN --mount=type=bind,from=builder,source=/usr/share/python-wheels,target=/tmp/python-wheels \
    python -c "import glob,sys,runpy; sys.path.insert(0,glob.glob('/tmp/python-wheels/pip-*.whl')[0]); runpy.run_module('pip',run_name='__main__')" check

# Decode video with NVDEC; neither service ships the PyAV/decord FFmpeg wheels.
RUN python -c "import importlib.util; assert all(importlib.util.find_spec(name) is None for name in ('av', 'decord'))"
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD python -c "import os, urllib.request; port=os.environ.get('NIM_HTTP_API_PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/health/ready', timeout=2).read()"
CMD ["python", "-m", "src.cosmos_embed_oss.server"]

# Default builds must pass checkpoint validation on the target architecture.
# The runtime target supports inspection when cross-platform emulation fails.
FROM runtime AS validated
RUN python -m src.cosmos_embed_oss.runtime_check --json \
    && python -m pytest -o addopts= -p no:cacheprovider /app/runtime-tests -q --tb=short
