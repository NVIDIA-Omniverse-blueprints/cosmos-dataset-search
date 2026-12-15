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
"""Admin endpoints for Milvus-specific operations (e.g., manual flush).

These endpoints are intended for operational or testing use-cases where callers
need deterministic durability / query-visibility guarantees that exceed Milvus'
background flush scheduler.
"""

from __future__ import annotations

import logging
from datetime import datetime

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from pymilvus import Collection

from haystack import Pipeline as HaystackPipeline  # type: ignore
from src.haystack.components.vector_store import (
    is_lance_document_store,
    is_vector_document_store,
)
from src.visual_search.common.apis.collections import GetCollection, GetPipeline
from src.visual_search.common.models import Collection as CollectionModel
from src.visual_search.common.openapi_contract import error_responses
from src.visual_search.common.pipelines import EnabledPipeline, get_document_stores
from src.visual_search.v1.apis.utils.milvus_utils import create_safe_name

logger = logging.getLogger(__name__)

router = APIRouter()


class FlushResponse(BaseModel):
    """Response returned after a successful manual flush."""

    id: str
    flushed_at: datetime
    message: str = "Collection flushed successfully."


@router.post(
    "/admin/collections/{collection_id}/flush",
    response_model=FlushResponse,
    tags=["Admin", "Collections"],
    summary="Make recent collection writes durable and searchable immediately.",
    operation_id="flush_collection",
    responses=error_responses(400, 404, 422, 500),
)
def flush_collection(
    *,
    collection: CollectionModel = GetCollection,  # Collection metadata from database
    pipeline: EnabledPipeline = GetPipeline,  # EnabledPipeline for this collection
) -> FlushResponse:
    """Flush the selected vector store backing *collection_id*.

    The call blocks until Milvus persists the sealed segment to its storage
    backend (local disk or object storage) and reloads the collection to make
    the new segment searchable.

    LanceDB writes are already durable and visible. For an IVF_FLAT collection,
    this call rebuilds its visual index to include all committed rows. It does
    not compact data files or remove historical versions.
    """

    index_pipeline: HaystackPipeline = pipeline.index_pipeline
    index_name = create_safe_name(collection.id)

    flushed_one = False
    for document_store in get_document_stores(index_pipeline):
        if not is_vector_document_store(document_store):
            continue

        try:
            if is_lance_document_store(document_store):
                document_store.flush(index_name)
                flushed_one = True
                continue
            milvus_collection = Collection(
                name=index_name, using=document_store.client._using
            )
            milvus_collection.flush()
            logger.debug(
                "Flush finished for collection %s; num_entities=%s",
                index_name,
                milvus_collection.num_entities,
            )
            try:
                milvus_collection.load()
            except Exception as load_exc:
                logger.warning(
                    "Failed to load collection %s after flush: %s", index_name, load_exc
                )
            flushed_one = True
        except Exception as exc:
            logger.error("Failed to flush collection %s: %s", index_name, exc)
            raise HTTPException(status_code=500, detail=f"Flush failed: {exc}") from exc

    if not flushed_one:
        # This should only happen if the pipeline uses a non-Milvus document store.
        raise HTTPException(
            status_code=404,
            detail="No supported vector document store found for this collection.",
        )

    return FlushResponse(id=collection.id, flushed_at=datetime.utcnow())
