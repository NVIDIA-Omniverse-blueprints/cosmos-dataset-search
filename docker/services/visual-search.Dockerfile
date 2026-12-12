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

# Local Python 3.12 intermediate produced by `make build-python-base`.
ARG PYTHON_BASE_IMAGE=cds-python-base:2.0.0
FROM ${PYTHON_BASE_IMAGE}

# Switch to appuser before copying
USER appuser

# Media decoding belongs to CE1; keep decoder wheels out of the API image.
RUN python -c "import importlib.util; assert all(importlib.util.find_spec(name) is None for name in ('av', 'decord'))"

# Copy application code
COPY --chown=appuser:appuser src/triton /app/src/triton
COPY --chown=appuser:appuser src/models /app/src/models
COPY --chown=appuser:appuser src/haystack /app/src/haystack
COPY --chown=appuser:appuser src/wrappers /app/src/wrappers
COPY --chown=appuser:appuser src/visual_search /app/src/visual_search
COPY --chown=appuser:appuser ./LICENSE /app/LICENSE
COPY --chown=appuser:appuser ./OSS_SOURCES.txt /app/OSS_SOURCES.txt
COPY --chown=appuser:appuser ACKNOWLEDGEMENTS.txt cosmos_visual_search_service_oss.tar.gz /app/
RUN test -s /app/ACKNOWLEDGEMENTS.txt \
    && ! grep -q '^oid sha256:' /app/ACKNOWLEDGEMENTS.txt \
    && gzip -t /app/cosmos_visual_search_service_oss.tar.gz \
    && python -c "import tarfile; archive = tarfile.open('/app/cosmos_visual_search_service_oss.tar.gz', 'r:gz'); assert archive.getmembers(), 'Source archive is empty'; archive.close()"

# Docker copies this directory ownership into a new LanceDB named volume.
RUN mkdir -p /app/data/lancedb

# Expose port (default 8000, configurable via GUNICORN_PORT)
EXPOSE 8000

# Health check - use GUNICORN_PORT environment variable or default to 8000
# Check the selected storage backend as well as the HTTP process.
HEALTHCHECK --interval=30s --timeout=30s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://localhost:' + os.getenv('GUNICORN_PORT', '8000') + os.getenv('FASTAPI_ROOT_PATH', '').rstrip('/') + '/v1/ready', timeout=20)"

# Set Python path and run the application using gunicorn wrapper
ENV PYTHONPATH="/app"
CMD ["python", "/app/src/wrappers/gunicorn_wrapper.py", "src/visual_search/main.py", "app"]
