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

"""Health endpoint for the caption embedding microservice."""

from fastapi import APIRouter

from src.haystack.components.caption.caption_embedding_nim_client import (
    CaptionEmbeddingNIMClient,
    CaptionEmbeddingNIMValidationError,
    caption_embedding_config_metadata,
)

router = APIRouter(tags=["Captions"])
_caption_embedding_nim_client: CaptionEmbeddingNIMClient | None = None


def _get_caption_embedding_nim_client() -> CaptionEmbeddingNIMClient:
    global _caption_embedding_nim_client
    if _caption_embedding_nim_client is None:
        _caption_embedding_nim_client = CaptionEmbeddingNIMClient()
    return _caption_embedding_nim_client


def clear_caption_embedding_nim_client_cache() -> None:
    """Clear cached caption embedding microservice client for tests and app lifecycle hooks."""
    global _caption_embedding_nim_client
    _caption_embedding_nim_client = None


@router.get(
    "/caption-embedding-nim/health",
    summary="Check Caption Embedding microservice health",
)
async def caption_embedding_nim_health() -> dict:
    """Report reachability or provider-aware configuration failure metadata."""
    try:
        client = _get_caption_embedding_nim_client()
    except CaptionEmbeddingNIMValidationError as exc:
        return {
            "status": "unavailable",
            **caption_embedding_config_metadata(),
            "error": str(exc),
        }
    return client.health()
