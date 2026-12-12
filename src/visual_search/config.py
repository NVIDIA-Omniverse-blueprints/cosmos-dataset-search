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

import logging
import os
from collections.abc import Mapping
from typing import Any, ClassVar, Dict, List

from pydantic import BaseModel, Field, model_validator

from src.haystack.components.caption.caption_embedding_providers import (
    DEFAULT_CAPTION_EMBED_BATCH as DEFAULT_CAPTION_EMBED_BATCH,
)
from src.haystack.components.caption.caption_embedding_providers import (
    DEFAULT_CAPTION_EMBED_DIM as DEFAULT_CAPTION_EMBED_DIM,
)
from src.haystack.components.caption.caption_embedding_providers import (
    DEFAULT_CAPTION_EMBED_ENDPOINT_PATH as DEFAULT_CAPTION_EMBED_ENDPOINT_PATH,
)
from src.haystack.components.caption.caption_embedding_providers import (
    DEFAULT_CAPTION_EMBED_HEALTH_PATH as DEFAULT_CAPTION_EMBED_HEALTH_PATH,
)
from src.haystack.components.caption.caption_embedding_providers import (
    DEFAULT_CAPTION_EMBED_MODEL as DEFAULT_CAPTION_EMBED_MODEL,
)
from src.haystack.components.caption.caption_embedding_providers import (
    DEFAULT_CAPTION_EMBED_NIM_URL as DEFAULT_CAPTION_EMBED_NIM_URL,
)
from src.haystack.components.caption.caption_embedding_providers import (
    DEFAULT_CAPTION_EMBED_PROVIDER as DEFAULT_CAPTION_EMBED_PROVIDER,
)
from src.haystack.components.caption.caption_embedding_providers import (
    DEFAULT_CAPTION_EMBED_REQUEST_FORMAT as DEFAULT_CAPTION_EMBED_REQUEST_FORMAT,
)
from src.haystack.components.caption.caption_embedding_providers import (
    NEMOTRON3_CAPTION_EMBED_DIM as NEMOTRON3_CAPTION_EMBED_DIM,
)
from src.haystack.components.caption.caption_embedding_providers import (
    NEMOTRON3_CAPTION_EMBED_ENDPOINT_PATH as NEMOTRON3_CAPTION_EMBED_ENDPOINT_PATH,
)
from src.haystack.components.caption.caption_embedding_providers import (
    NEMOTRON3_CAPTION_EMBED_HEALTH_PATH as NEMOTRON3_CAPTION_EMBED_HEALTH_PATH,
)
from src.haystack.components.caption.caption_embedding_providers import (
    NEMOTRON3_CAPTION_EMBED_MODEL as NEMOTRON3_CAPTION_EMBED_MODEL,
)
from src.haystack.components.caption.caption_embedding_providers import (
    NEMOTRON3_CAPTION_EMBED_PROVIDER as NEMOTRON3_CAPTION_EMBED_PROVIDER,
)
from src.haystack.components.caption.caption_embedding_providers import (
    NEMOTRON3_CAPTION_EMBED_REQUEST_FORMAT as NEMOTRON3_CAPTION_EMBED_REQUEST_FORMAT,
)
from src.haystack.components.caption.caption_embedding_providers import (
    PROVIDER_DEFAULTS,
)

logger = logging.getLogger(__name__)


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name, "").strip()
    return value or default


def _env_optional_str(name: str, default: str = "") -> str:
    value = os.getenv(name, "").strip()
    return value or default


def _env_prefix(name: str, default: str = "") -> str:
    value = os.getenv(name, "")
    return value if value else default


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        parsed = int(value)
    except ValueError as exc:
        logger.warning(
            "%s must be an integer; falling back to default %s", name, default
        )
        return default
    if parsed <= 0:
        logger.warning("%s must be positive; falling back to default %s", name, default)
        return default
    return parsed


class Settings(BaseModel):
    @model_validator(mode="before")
    @classmethod
    def resolve_caption_provider_defaults(cls, values: Any) -> Any:
        if not isinstance(values, Mapping):
            return values
        values = dict(values)
        provider = values.get(
            "caption_embed_provider",
            _env_str("CAPTION_EMBED_PROVIDER", DEFAULT_CAPTION_EMBED_PROVIDER),
        )
        if isinstance(provider, str):
            provider = provider.strip().lower() or DEFAULT_CAPTION_EMBED_PROVIDER
        if not isinstance(provider, str) or provider not in PROVIDER_DEFAULTS:
            allowed = ", ".join(sorted(PROVIDER_DEFAULTS))
            raise ValueError(f"CAPTION_EMBED_PROVIDER must be one of: {allowed}")
        values["caption_embed_provider"] = provider
        defaults = PROVIDER_DEFAULTS[provider]
        # Init arguments win over environment overrides. Only missing fields
        # derive defaults from that provider instead of the environment's provider.
        for field, default in (
            ("caption_embed_model", defaults.model),
            ("caption_embed_endpoint_path", defaults.embeddings_path),
            ("caption_embed_health_path", defaults.health_path),
            ("caption_embed_request_format", defaults.request_format),
        ):
            if field not in values:
                values[field] = _env_str(field.upper(), default)
        if "caption_embed_dim" not in values:
            values["caption_embed_dim"] = _env_int(
                "CAPTION_EMBED_DIM", defaults.embedding_dim
            )
        return values

    debug: bool = False
    caption_embed_provider: str = Field(
        default=DEFAULT_CAPTION_EMBED_PROVIDER,
        description="Caption embedding provider selector.",
    )
    caption_embed_nim_url: str = Field(
        default_factory=lambda: _env_str(
            "CAPTION_EMBED_NIM_URL", DEFAULT_CAPTION_EMBED_NIM_URL
        ),
        description="Base URL for the caption embedding microservice.",
    )
    caption_embed_model: str = Field(
        default=DEFAULT_CAPTION_EMBED_MODEL,
        description="Caption embedding microservice model value.",
    )
    caption_embed_dim: int = Field(
        default=DEFAULT_CAPTION_EMBED_DIM,
        description="Caption embedding vector dimension.",
    )
    caption_embed_endpoint_path: str = Field(
        default=DEFAULT_CAPTION_EMBED_ENDPOINT_PATH,
        description="Caption embedding request path on the configured service.",
    )
    caption_embed_health_path: str = Field(
        default=DEFAULT_CAPTION_EMBED_HEALTH_PATH,
        description="Caption embedding service health path.",
    )
    caption_embed_request_format: str = Field(
        default=DEFAULT_CAPTION_EMBED_REQUEST_FORMAT,
        description="Caption embedding request format.",
    )
    caption_embed_batch: int = Field(
        default_factory=lambda: _env_int(
            "CAPTION_EMBED_BATCH", DEFAULT_CAPTION_EMBED_BATCH
        ),
        description="Maximum captions per embedding microservice request.",
    )
    caption_embed_embedding_type: str = Field(
        default_factory=lambda: _env_optional_str("CAPTION_EMBED_EMBEDDING_TYPE"),
        description="Optional embedding_type value for caption embedding requests.",
    )
    caption_embed_modality: str = Field(
        default_factory=lambda: _env_optional_str("CAPTION_EMBED_MODALITY"),
        description="Optional modality value for caption embedding requests.",
    )
    caption_embed_query_input_type: str = Field(
        default_factory=lambda: _env_optional_str("CAPTION_EMBED_QUERY_INPUT_TYPE"),
        description="Optional input_type value for caption embedding query requests.",
    )
    caption_embed_passage_input_type: str = Field(
        default_factory=lambda: _env_optional_str("CAPTION_EMBED_PASSAGE_INPUT_TYPE"),
        description="Optional input_type value for caption embedding passage requests.",
    )
    caption_embed_query_prefix: str = Field(
        default_factory=lambda: _env_prefix("CAPTION_EMBED_QUERY_PREFIX"),
        description="Optional prefix prepended to query text before embedding.",
    )
    caption_embed_passage_prefix: str = Field(
        default_factory=lambda: _env_prefix("CAPTION_EMBED_PASSAGE_PREFIX"),
        description="Optional prefix prepended to passage text before embedding.",
    )
    caption_embed_truncate: str = Field(
        default_factory=lambda: _env_optional_str("CAPTION_EMBED_TRUNCATE"),
        description="Optional truncation policy for embedding services that support it.",
    )
    cors_allowed_domains: List[str] = [
        "http://localhost:8080",
        "https://localhost:8080",
        "http://localhost:3000",
        "https://ui.dev.vius.cv.nvidia.com",
        "https://ui.staging.vius.cv.nvidia.com",
        "https://ui.prod.vius.cv.nvidia.com",
        "https://ui.vius.cv.nvidia.com",
        "*",  # Waabi # TODO - this is a security hole. For cvds_blueprint, we need to modify our ingress to inject localhost:8080 as the client header.
    ]
    openapi_tags: ClassVar[List[Dict[str, str]]] = [
        {"name": "Collections", "description": "Operations related to collections."},
        {
            "name": "Datasets",
            "description": "Operations related to dataset storage configuration.",
        },
        {
            "name": "Projects",
            "description": "Operations related to projects and saved search results.",
        },
        {
            "name": "Document Indexing",
            "description": "Operations related to documents.",
        },
        {"name": "Health", "description": "Operations related to health."},
        {"name": "Annotations", "description": "Operations related to annotations."},
        {
            "name": "Retrieval",
            "description": "Operations related to document retrieval.",
        },
    ]
    if os.getenv("EXPOSE_BACKFILL_ENDPOINT"):
        openapi_tags.append(
            {
                "name": "Backfill",
                "description": "Operations related to backfilling sessions.",
            }
        )


settings = Settings()
