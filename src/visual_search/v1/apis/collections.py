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
from contextlib import ExitStack
from datetime import datetime
from typing import Optional
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Query
from pydantic import TypeAdapter, ValidationError

from haystack import Pipeline as HaystackPipeline
from src.haystack.components.vector_store import (
    is_lance_document_store,
    is_vector_document_store,
)
from src.visual_search.common.apis.collections import (
    GetCollection,
    GetPipeline,
    MaybeGetPipeline,
)
from src.visual_search.common.cradio_v4 import (
    collection_init_params,
    collection_metadata_config,
)
from src.visual_search.common.db_models import create_collection as db_create_collection
from src.visual_search.common.db_models import delete_collection as db_delete_collection
from src.visual_search.common.db_models import list_collections
from src.visual_search.common.db_models import update_collection as db_update_collection
from src.visual_search.common.models import (
    Collection,
    CollectionCreate,
    CollectionId,
    CollectionInfoListResponse,
    CollectionInfoResponse,
    CollectionListResponse,
    CollectionPatch,
    CollectionResponse,
    DeleteResponse,
    make_path_with_id_restrictions,
)
from src.visual_search.common.multicamera import (
    CameraAdvisorConfig,
    CameraBundleConfig,
    CameraRerankerConfig,
    get_multicamera_config,
)
from src.visual_search.common.pyramidal import prepare_pyramidal_collection
from src.visual_search.v1.apis.utils.milvus_utils import create_safe_name

from ...common.pipelines import (
    EnabledPipeline,
    caption_mutation_context,
    enabled_pipelines,
    get_all_pipelines,
    get_document_stores,
    get_pipeline_by_collection,
)

router = APIRouter()
logger = logging.getLogger(__name__)


def create_new_collection(
    collection: CollectionCreate,
    id: Optional[CollectionId] = None,
) -> Collection:
    """
    Create a new collection and initialize its selected vector store.

    This helper function handles the core logic of collection creation, including
    ID generation, validation, metadata storage, and vector index initialization.

    Args:
        collection: CollectionCreate object containing pipeline, name, tags, and configuration.
        id: Optional exact collection ID. If not provided, one will be generated.

    Returns:
        Created Collection object with assigned ID and creation timestamp.

    Raises:
        HTTPException: If a collection with the specified ID already exists (409).
    """
    if id is not None:
        try:
            id = TypeAdapter(CollectionId).validate_python(id)
        except ValidationError as exc:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Collection ID must start with a letter or underscore, contain "
                    "only ASCII letters, digits and underscores, and be at most "
                    "64 characters. Custom IDs are never normalized."
                ),
            ) from exc
    collection = prepare_pyramidal_collection(collection)
    metadata_config = collection_metadata_config(
        collection.pipeline, collection.metadata_config
    )
    if id is not None:
        collections = list_collections()
        stored_collection = next((c for c in collections if c.id == str(id)), None)
        if stored_collection is not None:
            raise HTTPException(
                status_code=409,
                detail=f"Specified collection ID {id} already exists",
            )
    stored_collection = Collection(
        pipeline=collection.pipeline,
        name=collection.name,
        tags=collection.tags,
        init_params=collection_init_params(collection.pipeline, collection.init_params),
        cameras=collection.cameras,
        id=id if id is not None else create_safe_name(str(uuid4())),
        created_at=datetime.utcnow(),
    )
    index_pipeline = get_pipeline_by_collection(collection).index_pipeline
    stores = [
        store
        for store in get_document_stores(index_pipeline)
        if is_vector_document_store(store)
    ]
    with ExitStack() as lifecycle:
        # Hold the same process-safe lock used by Lance deletion through both
        # the precheck and rollback. Otherwise a failed creator can delete a
        # replacement collection that another worker created under the same ID.
        for store in sorted(stores, key=lambda item: item.uri):
            if is_lance_document_store(store):
                lifecycle.enter_context(store.collection_creation_lock())
        index_name = create_safe_name(stored_collection.id)
        if any(store.client.has_collection(index_name) for store in stores):
            raise HTTPException(
                status_code=409,
                detail=f"Storage for collection ID {stored_collection.id} already exists",
            )
        db_create_collection(stored_collection)
        attempted = []
        try:
            for document_store in stores:
                attempted.append(document_store)
                document_store.create_index(
                    index=index_name,
                    collection_config=collection.collection_config,
                    index_config=collection.index_config,
                    metadata_config=metadata_config,
                )
        except Exception:
            # Milvus has no equivalent cross-process lifecycle lock here. Keep
            # its prior failure behavior: report the original error without
            # dropping tables or registry entries whose ownership is uncertain.
            if not stores or not all(is_lance_document_store(s) for s in stores):
                raise
            for document_store in attempted:
                try:
                    if document_store.client.has_collection(index_name):
                        document_store.delete_index(index=index_name)
                except Exception:
                    logger.exception(
                        "Failed to clean up incomplete index %s", index_name
                    )
            try:
                db_delete_collection(stored_collection.id)
            except Exception:
                logger.exception(
                    "Failed to clean up incomplete collection %s", index_name
                )
            raise

    return stored_collection


@router.post(
    "/collections",
    response_model=CollectionResponse,
    responses={
        200: {"description": "Collection successfully created."},
        400: {"description": "Pipeline does not exist."},
        409: {"description": "Collection ID specified already exists."},
        422: {
            "description": "Unable to create collection, invalid parameters provided."
        },
    },
    tags=["Collections"],
    summary="Create a collection",
    operation_id="create_collection",
)
def create_collection(
    *,
    collection: CollectionCreate,
    id: Optional[CollectionId] = Query(
        None,
        description=(
            "Exact custom ID: 1-64 ASCII letters, digits or underscores, starting "
            "with a letter or underscore. Invalid IDs return 422; IDs are never "
            "rewritten. Omit this parameter to generate an ID."
        ),
    ),
) -> CollectionResponse:
    """Create a new collection with the given pipeline."""

    stored_collection = create_new_collection(collection, id)

    return CollectionResponse(collection=stored_collection)  # type: ignore


@router.get(
    "/collections",
    response_model=CollectionListResponse,
    responses={
        200: {"description": "Successful collection listing."},
    },
    tags=["Collections"],
    summary="List all collections",
    operation_id="get_collections",
)
def get_collections() -> CollectionListResponse:
    """Retrieve all collections."""

    pipelines = get_all_pipelines()
    allowed_collections = []

    collections = list_collections()
    allowed_collections = [
        collection for collection in collections if collection.pipeline in pipelines
    ]

    return CollectionListResponse(collections=allowed_collections)


@router.get(
    "/pipelines/{pipeline_id}/collections",
    response_model=CollectionInfoListResponse,
    responses={
        200: {"description": "Successful collection info listing."},
    },
    tags=["Collections"],
    summary="List all collection info in a pipeline",
    operation_id="get_pipeline_collections",
)
def get_pipeline_collections(
    pipeline_id: str = make_path_with_id_restrictions("Identifier for the pipeline."),
) -> CollectionInfoListResponse:
    """Retrieve all collections with info"""

    pipeline_collections = []
    collections = list_collections()

    for collection in collections:
        if (
            collection.pipeline == pipeline_id
            and collection.pipeline in enabled_pipelines
        ):
            documents_count = 0
            index_pipeline: HaystackPipeline = get_pipeline_by_collection(
                collection
            ).index_pipeline
            index_name = create_safe_name(collection.id)
            for document_store in get_document_stores(index_pipeline):
                if is_vector_document_store(document_store):
                    documents_count += document_store.get_embedding_count(
                        collection_name=index_name
                    )
            collection_info = CollectionInfoResponse(
                collection=collection, total_documents_count=documents_count
            )
            pipeline_collections.append(collection_info)

    return CollectionInfoListResponse(collections=pipeline_collections)


@router.get(
    "/collections/{collection_id}",
    response_model=CollectionInfoResponse,
    responses={
        200: {"description": "Successful collection retrieval."},
        404: {"description": "Collection does not exist."},
        422: {
            "description": (
                "Unable to retrieve collection due to validation "
                "error while processing request."
            )
        },
    },
    tags=["Collections"],
    summary="Return collection details",
    operation_id="get_collection",
)
def get_collection_api(
    pipeline: EnabledPipeline = GetPipeline,
    collection: Collection = GetCollection,
) -> CollectionInfoResponse:
    """Retrieve a collection by ID."""

    index_pipeline: HaystackPipeline = get_pipeline_by_collection(
        collection
    ).index_pipeline

    # TODO: what do we do if there are more than one BaseRetriever?
    documents_count = 0
    index_name = create_safe_name(collection.id)
    for document_store in get_document_stores(index_pipeline):
        if is_vector_document_store(document_store):
            documents_count += document_store.get_embedding_count(
                collection_name=index_name
            )

    return CollectionInfoResponse(
        collection=collection, total_documents_count=documents_count
    )


@router.patch(
    "/collections/{collection_id}",
    responses={
        200: {"description": "Successful update of collection."},
        404: {"description": "Collection does not exist."},
        422: {"description": """
                Unable to update collection due to validation error while processing request.
            """},
    },
    response_model=CollectionResponse,
    summary="Update a collection",
    description="""
        Name, tags and camera prompt settings are mutable. The pipeline and
        indexed camera layout cannot be changed.
    """,
    tags=["Collections"],
    operation_id="update_collection",
)
def update_collection(
    *,
    collection: Collection = GetCollection,
    patch: CollectionPatch,
) -> CollectionResponse:
    """
    Update a collection's mutable attributes.

    The pipeline and indexed camera layout are immutable. Camera
    prompt updates merge only the explicitly supplied settings.

    Args:
        collection: The existing collection object (injected by GetCollection dependency).
        patch: CollectionPatch object containing the fields to update.

    Returns:
        CollectionResponse containing the updated collection.
    """
    updates = {}
    if patch.name:
        updates["name"] = patch.name
    if patch.tags:
        updates["tags"] = patch.tags
    if (
        patch.camera_advisor is not None
        or patch.camera_reranker is not None
        or patch.camera_view_bundle is not None
    ):
        camera_config = get_multicamera_config(collection)
        if camera_config is None:
            raise HTTPException(
                status_code=422,
                detail="Camera prompt settings require a multicamera collection.",
            )
        prompt_updates = {}
        if patch.camera_advisor is not None:
            prompt_updates["advisor"] = CameraAdvisorConfig.model_validate(
                {
                    **camera_config.advisor.model_dump(),
                    **patch.camera_advisor.model_dump(exclude_unset=True),
                }
            )
        if patch.camera_reranker is not None:
            prompt_updates["reranker"] = CameraRerankerConfig.model_validate(
                {
                    **camera_config.reranker.model_dump(),
                    **patch.camera_reranker.model_dump(exclude_unset=True),
                }
            )
        if patch.camera_view_bundle is not None:
            prompt_updates["view_bundle"] = CameraBundleConfig.model_validate(
                {
                    **camera_config.view_bundle.model_dump(),
                    **patch.camera_view_bundle.model_dump(exclude_unset=True),
                }
            )
        updated_config = camera_config.model_copy(update=prompt_updates)
        updates["init_params"] = {
            **(collection.init_params or {}),
            "multicamera": updated_config.model_dump(),
        }
        updates["cameras"] = ",".join(updated_config.camera_names)

    # Persist changes to database
    updated_collection = db_update_collection(collection.id, updates)
    return CollectionResponse(collection=updated_collection)


@router.delete(
    "/collections/{collection_id}",
    responses={
        200: {"description": "Successful collection deletion."},
        404: {"description": "Collection does not exist."},
        422: {
            "description": (
                "Unable to delete collection due to validation "
                "error while processing request."
            )
        },
    },
    tags=["Collections"],
    operation_id="delete_collection",
)
def delete_collection(
    *,
    collection: Collection = GetCollection,
    pipeline: EnabledPipeline | None = MaybeGetPipeline,
) -> DeleteResponse:
    """Delete a collection by ID."""
    try:
        with caption_mutation_context(collection.id) as caption_scopes:
            db_delete_collection(collection.id)
            for scope in caption_scopes.values():
                scope.cancel_publications()
        return DeleteResponse(
            message=f"Collection {collection.id} deleted successfully.",
            id=str(collection.id),
            deleted_at=datetime.utcnow(),
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error deleting collection {collection.id}: {str(e)}",
        )
