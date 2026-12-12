# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Canonical provider defaults shared by application settings and HTTP clients."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

QWEN3_PROVIDER = "qwen3"
NEMOTRON3_PROVIDER = "nemotron3"
NEMOTRON3_CAPTION_EMBED_PROVIDER = NEMOTRON3_PROVIDER
NEMOTRON3_CAPTION_EMBED_MODEL = "nvidia/Nemotron-3-Embed-8B-BF16"
NEMOTRON3_CAPTION_EMBED_MODEL_NAME = "Nemotron 3 Embed 8B BF16"
DEFAULT_CAPTION_EMBED_NIM_URL = "http://localhost:8001"
NEMOTRON3_CAPTION_EMBED_DIM = 4096
NEMOTRON3_CAPTION_EMBED_ENDPOINT_PATH = "/v2/embed"
NEMOTRON3_CAPTION_EMBED_HEALTH_PATH = "/health"
NEMOTRON3_CAPTION_EMBED_REQUEST_FORMAT = "cohere_v2"
DEFAULT_CAPTION_EMBED_PROVIDER = NEMOTRON3_PROVIDER
DEFAULT_MODEL_ALIAS = NEMOTRON3_CAPTION_EMBED_MODEL
DEFAULT_CAPTION_EMBED_MODEL = NEMOTRON3_CAPTION_EMBED_MODEL
CAPTION_EMBED_MODEL_NAME = NEMOTRON3_CAPTION_EMBED_MODEL_NAME
DEFAULT_CAPTION_EMBED_DIM = NEMOTRON3_CAPTION_EMBED_DIM
DEFAULT_CAPTION_EMBED_ENDPOINT_PATH = NEMOTRON3_CAPTION_EMBED_ENDPOINT_PATH
DEFAULT_CAPTION_EMBED_HEALTH_PATH = NEMOTRON3_CAPTION_EMBED_HEALTH_PATH
DEFAULT_CAPTION_EMBED_REQUEST_FORMAT = NEMOTRON3_CAPTION_EMBED_REQUEST_FORMAT
DEFAULT_CAPTION_EMBED_BATCH = 64
MAX_CAPTION_EMBED_BATCH = 64
REQUEST_FORMAT_OPENAI = "openai"
REQUEST_FORMAT_COHERE_V2 = "cohere_v2"
SUPPORTED_REQUEST_FORMATS = {REQUEST_FORMAT_OPENAI, REQUEST_FORMAT_COHERE_V2}


@dataclass(frozen=True)
class ProviderDefaults:
    model: str
    model_name: str
    embedding_dim: int
    embeddings_path: str
    health_path: str
    request_format: str
    embedding_type: Optional[str] = None
    modality: Optional[str] = None
    query_input_type: Optional[str] = None
    passage_input_type: Optional[str] = None
    query_prefix: Optional[str] = None
    passage_prefix: Optional[str] = None
    truncate: Optional[str] = None


PROVIDER_DEFAULTS = {
    QWEN3_PROVIDER: ProviderDefaults(
        model="qwen3-embedding",
        model_name="Qwen3-Embedding-8B",
        embedding_dim=4096,
        embeddings_path="/v1/embeddings",
        health_path="/health",
        request_format=REQUEST_FORMAT_OPENAI,
    ),
    NEMOTRON3_PROVIDER: ProviderDefaults(
        model=NEMOTRON3_CAPTION_EMBED_MODEL,
        model_name=NEMOTRON3_CAPTION_EMBED_MODEL_NAME,
        embedding_dim=NEMOTRON3_CAPTION_EMBED_DIM,
        embeddings_path=NEMOTRON3_CAPTION_EMBED_ENDPOINT_PATH,
        health_path=NEMOTRON3_CAPTION_EMBED_HEALTH_PATH,
        request_format=NEMOTRON3_CAPTION_EMBED_REQUEST_FORMAT,
        embedding_type="float",
        query_input_type="query",
        passage_input_type="document",
        truncate="END",
    ),
}
