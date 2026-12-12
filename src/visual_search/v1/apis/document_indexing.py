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

import base64
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime
from hashlib import sha256
from http import HTTPStatus
from typing import Annotated, Any, Dict, Generator, List, Optional, Union
from uuid import uuid4

import pandas as pd
import pyarrow as pa
import requests
from fastapi import APIRouter, Body, HTTPException, Path
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from haystack import Document as HaystackDocument
from haystack import Pipeline as HaystackPipeline
from haystack.dataclasses import ByteStream
from src.haystack.components.document_identity import (
    PRECOMPUTED_IDENTITY,
    RAW_IDENTITY_PREFIX,
    UPLOAD_IDENTITY,
    reject_upload_identity,
)
from src.haystack.components.milvus.schema_utils import MetadataConfig
from src.haystack.components.vector_store import (
    backend_for_store,
    is_vector_document_store,
)
from src.haystack.components.video.cosmos_multicam_embedder import (
    normalize_multicamera_documents,
)
from src.haystack.components.video.cosmos_video_embedder import CosmosEmbedInputError
from src.visual_search.common.document_locks import document_replacement_lock
from src.visual_search.common.multicamera import (
    get_multicamera_config,
    multicamera_document_id,
    normalize_camera_metadata,
)
from src.visual_search.common.openapi_contract import error_responses
from src.visual_search.common.remote_fetch import (
    FetchError,
    FetchPolicyError,
    download_text,
)
from src.visual_search.exceptions import InputValidationError

from ...common.apis.collections import GetCollection, GetCollectionModel, GetPipeline
from ...common.cradio_v4 import reject_external_vectors
from ...common.document_ingestion_validation import validate_document_uploads
from ...common.models import (
    DOCUMENT_ID_SCHEMA_EXTRA,
    BulkEmbeddingsIngestRequest,
    BulkEmbeddingsIngestResponse,
    Collection,
    DeleteResponse,
    Document,
    DocumentId,
    DocumentResponse,
    DocumentUploadEmbedding,
    DocumentUploadJson,
    DocumentUploadUrl,
    ExistenceCheckMode,
    MimeType,
    validate_search_filter,
    validate_video_frames_format,
)
from ...common.pipelines import (
    EnabledPipeline,
    caption_mutation_context,
    get_document_stores,
    get_pipeline_by_collection,
    run_index_pipeline,
)
from ...common.pyramidal import (
    PREEMBEDDED_ERROR,
    PYRAMIDAL_PIPELINE,
    source_windows_filter,
    temporal_pyramid_for_collection,
)
from ...logger import logger
from .collections import create_safe_name

router = APIRouter()


@router.post(
    "/collections/{collection_id}/documents",
    responses={
        **error_responses(400, 404, 415, 422, 500, 502),
        200: {"description": "Document successfully added to the collection."},
    },
    tags=["Document Indexing"],
    summary="Add multiple documents for indexing",
    description="""

        Use this endpoint to ingest files which are then processed by the specified pipeline.
        Unsupported media types for the selected pipeline return HTTP 415 before
        downloading or replacing existing documents. Invalid HTTP(S) URL syntax
        and precomputed vectors with a different dimension from the collection
        return HTTP 422. A supplied dataset_id is preserved in the stored document
        and returned in this response.
        If keyword caption publication is temporarily unavailable after documents
        are saved, the response sets caption_publication_pending to true. Saved
        document IDs remain valid and captions are retried automatically; do not
        re-upload the documents. Failure to persist a caption's retry intent occurs
        before its downstream visual write and fails the request.
        The request limit defaults to 100 documents and is configured by the server
        MAX_DOCS_PER_UPLOAD environment variable. The live schema reports the configured
        startup limit; deployments may use a different value from this exported default.
        ignore_existing returns only newly indexed documents; skipped IDs are unchanged.
        If a raw upload matches only an ambiguous source_id alias, ignore_existing
        rejects the entire batch with HTTP 422 before processing any documents.
        Repeated document IDs within one request return HTTP 422 before processing,
        for every existence mode. Multicamera IDs are checked after clip/view
        normalization; omitted IDs remain independent new uploads. An ignore_existing
        preflight lookup failure returns HTTP 500 without converting, embedding or
        writing documents.
        Three types of models are supported:
        - DocumentUploadJson: this uploads `content`, encoded as base64 string if not plain text (e.g. image)
        - DocumentUploadUrl: this provides a `url`, which the service will try download.
            This is the recommended method for files on s3 buckets, as one can provide a presigned URL.
        - DocumentUploadEmbedding: this provides `embedding`, which is pre-computed on the client side.

        For example, to upload an image:
        ```
        endpoint = f"{retriever_base}/collections/{collection_id}/documents"

        def upload_local(file: str, endpoint: str) -> Dict[str, Any]:
            with open(file, "rb") as file:
                payload = {
                    "content": base64.b64encode(file.read()).decode("utf-8"),
                    "mime_type": "image/jpeg",
                }
            response = requests.post(endpoint, json=[payload])
            return response.json()

        def upload_remote(file: str, endpoint: str) -> Dict[str, Any]:
            payload = {
                "url": file,
                "mime_type": "image/jpeg",
            }
            response = requests.post(endpoint, json=[payload])
            return response.json()

        def upload_embedding(emb: List[float], endpoint: str) -> Dict[str, Any]:
            payload = {
                "embedding": emb,
                "mime_type": "image/jpeg",
            }
            response = requests.post(endpoint, json=[payload])
            return response.json()
        ```
    """,
    response_model=DocumentResponse,
    operation_id="add_documents",
    openapi_extra={
        "requestBody": {
            "content": {
                "application/json": {
                    "schema": {
                        "type": "array",
                        "maxItems": int(os.getenv("MAX_DOCS_PER_UPLOAD", 100)),
                    }
                }
            },
            "required": True,
        },
    },
)
async def index_documents(
    documents: List[
        Union[DocumentUploadJson, DocumentUploadUrl, DocumentUploadEmbedding]
    ],
    collection: Collection = GetCollectionModel,
    pipeline: EnabledPipeline = GetPipeline,
    existence_check_mode: ExistenceCheckMode = ExistenceCheckMode.MUST_CHECK,
) -> DocumentResponse:
    max_docs = int(os.getenv("MAX_DOCS_PER_UPLOAD", 100))
    if len(documents) > max_docs:
        raise HTTPException(
            status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
            detail=f"Maximum number of documents per request {max_docs}",
        )

    try:
        # Downloading, embedding and storing documents must not block the API's
        # event loop, including health probes in single-worker Lance deployments.
        return await run_in_threadpool(
            _index_documents,
            collection=collection,
            pipeline=pipeline,
            documents=documents,
            existence_check_mode=existence_check_mode,
        )
    except CosmosEmbedInputError as error:
        raise HTTPException(
            status_code=error.status_code,
            detail="The embedding service rejected the document media or source URL.",
        ) from error


def _download_url_data(url: str) -> bytes:
    """Fetch text through the same policy for every connection and redirect."""
    try:
        return download_text(url)
    except FetchPolicyError as error:
        raise HTTPException(400, str(error)) from error
    except FetchError as error:
        raise HTTPException(502, "Unable to download text import") from error


def _validate_video_frames_format(content: str) -> str:
    """Validate video_frames format and ensure exactly 8 frames.

    Args:
        content: The video_frames content string

    Returns:
        The validated and normalized content string

    Raises:
        HTTPException: If format is invalid or frame count is not 8
    """
    try:
        normalized, frame_count = validate_video_frames_format(content)
    except ValueError as e:
        raise HTTPException(status_code=HTTPStatus.UNPROCESSABLE_ENTITY, detail=str(e))

    if frame_count != 8:
        raise HTTPException(
            status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
            detail=f"video_frames requires exactly 8 frames, got {frame_count}",
        )

    return normalized


def _convert_to_haystack_document(
    document: Union[DocumentUploadJson, DocumentUploadUrl, DocumentUploadEmbedding],
) -> HaystackDocument:
    """Convert different document upload formats into Haystack document."""

    # augment document metadata
    id = str(uuid4()) if document.id is None else document.id
    metadata = dict(document.metadata or {})
    metadata.setdefault("source_id", id)
    metadata.update(
        indexed_at=datetime.utcnow().isoformat(),
        mime_type=document.mime_type.value,
    )
    if document.dataset_id is not None:
        metadata["_dataset_id"] = document.dataset_id

    # initialize additional haystack document attributes
    content: str = ""
    blob: Optional[ByteStream] = None
    embedding: Optional[List[float]] = None

    if isinstance(document, DocumentUploadJson):
        if document.mime_type == MimeType.TEXT:
            content = document.content
        elif document.content.startswith("data:video_frames/"):
            # Validate and pass through video_frames format
            content = _validate_video_frames_format(document.content)
        elif document.content.startswith("data:video/"):
            # Preserve already encoded CE1 media instead of adding another prefix.
            content = document.content
        else:
            # keep base64 as data URI for downstream embedder
            # Use correct media type prefix (image/ or video/)
            media_type = document.mime_type.value  # e.g., "image/jpeg" or "video/mp4"
            content = f"data:{media_type};base64,{document.content}"
    elif isinstance(document, DocumentUploadEmbedding):
        embedding = document.embedding
        content = None
    elif isinstance(document, DocumentUploadUrl):
        if document.mime_type == MimeType.TEXT:
            try:
                content = _download_url_data(document.url).decode("utf-8")
            except UnicodeDecodeError as error:
                raise HTTPException(
                    400, "Text import must contain UTF-8 text"
                ) from error
        else:
            content = document.url
            metadata["source_url"] = document.url
    else:
        raise TypeError(
            "Document is not `DocumentUploadJson`, `DocumentUploadUrl`, `DocumentUploadEmbedding`"
        )

    # generate haystack document
    return HaystackDocument(
        id=id,
        content=content,
        meta=metadata,
        embedding=embedding,
        blob=blob,
    )


def _validate_consistent_input_types(
    documents: List[
        Union[DocumentUploadJson, DocumentUploadEmbedding, DocumentUploadUrl]
    ],
) -> None:
    """Validate that all documents use consistent input types.

    The embedding pipeline requires all inputs to be of the same type:
    - All video_frames (base64 or presigned_url)
    - All regular video (base64 or presigned_url)
    - All embeddings

    Mixing video_frames with regular video, or base64 with presigned_url is not supported.

    Raises:
        HTTPException: If input types are inconsistent
    """
    if len(documents) <= 1:
        return

    has_video_frames = False
    has_regular_video_base64 = False
    has_regular_video_url = False
    has_embeddings = False

    for doc in documents:
        if isinstance(doc, DocumentUploadEmbedding):
            has_embeddings = True
        elif isinstance(doc, DocumentUploadUrl):
            has_regular_video_url = True
        elif isinstance(doc, DocumentUploadJson):
            if doc.content.startswith("data:video_frames/"):
                has_video_frames = True
            else:
                has_regular_video_base64 = True

    # Check for invalid combinations
    input_types = []
    if has_video_frames:
        input_types.append("video_frames")
    if has_regular_video_base64:
        input_types.append("video (base64)")
    if has_regular_video_url:
        input_types.append("video (URL)")
    if has_embeddings:
        input_types.append("embeddings")

    # video_frames cannot be mixed with regular video
    if has_video_frames and (has_regular_video_base64 or has_regular_video_url):
        raise HTTPException(
            status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
            detail=f"Cannot mix video_frames with regular video inputs in same request. "
            f"Found: {', '.join(input_types)}. Please submit them in separate requests.",
        )

    # base64 video cannot be mixed with URL video
    if has_regular_video_base64 and has_regular_video_url:
        raise HTTPException(
            status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
            detail=f"Cannot mix base64 video with URL video inputs in same request. "
            f"Found: {', '.join(input_types)}. Please submit them in separate requests.",
        )


def _index_documents(
    collection: Collection,
    pipeline: EnabledPipeline,
    documents: List[
        Union[DocumentUploadJson, DocumentUploadEmbedding, DocumentUploadUrl]
    ],
    existence_check_mode: ExistenceCheckMode = ExistenceCheckMode.CHECK_WITH_TIMEOUT,
) -> DocumentResponse:
    """Private method for indexing documents."""

    if any(isinstance(document, DocumentUploadEmbedding) for document in documents):
        reject_external_vectors(collection.pipeline)

    # Reject bypass routes before any store lookup/deletion.
    is_pyramidal = collection.pipeline == PYRAMIDAL_PIPELINE
    if is_pyramidal and any(
        isinstance(doc, DocumentUploadEmbedding) for doc in documents
    ):
        raise HTTPException(422, PREEMBEDDED_ERROR)
    # Validate consistent input types before processing
    _validate_consistent_input_types(documents)

    camera_config = get_multicamera_config(collection)
    if camera_config is not None:
        normalized_uploads = []
        try:
            for document in documents:
                metadata = normalize_camera_metadata(
                    document.metadata or {}, camera_config
                )
                identity = multicamera_document_id(
                    metadata["clip_id"], metadata["camera_view"]
                )
                metadata.setdefault("source_id", document.id or identity)
                normalized_uploads.append(
                    type(document).model_validate(
                        {
                            **document.model_dump(),
                            "id": identity,
                            "metadata": metadata,
                        }
                    )
                )
            if len({document.id for document in normalized_uploads}) != len(
                normalized_uploads
            ):
                raise ValueError(
                    "A multicamera batch must contain at most one document per clip and camera view."
                )
        except (ValueError, InputValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        documents = normalized_uploads

    # Validate the complete batch before skip filtering, conversion or writes.
    # Camera identity is clip/view based; omitted IDs are generated separately.
    supplied_ids = [document.id for document in documents if document.id is not None]
    if len(set(supplied_ids)) != len(supplied_ids):
        raise HTTPException(422, "Document IDs must be unique within a request.")

    # Get indexing pipeline
    index_pipeline: HaystackPipeline = get_pipeline_by_collection(
        collection
    ).index_pipeline

    # Get index name from collection id
    index_name = create_safe_name(collection.id)
    with ExitStack() as upload_locks:
        if existence_check_mode == ExistenceCheckMode.IGNORE_EXISTING:
            # A concurrent retry must observe the previous upload's committed
            # identity before deciding to skip, convert, or embed any document.
            # Acquire once here; the replacement phase reuses this same lock.
            identity_documents = [
                HaystackDocument(id=document.id, meta=document.metadata or {})
                for document in documents
            ]
            upload_locks.enter_context(
                document_replacement_lock(index_name, identity_documents)
            )
        stores = list(get_document_stores(index_pipeline))
        identity_capabilities = {}
        if camera_config is None and not is_pyramidal:
            for store in stores:
                identity_capabilities[id(store)] = (
                    bool(
                        store.client.describe_collection(
                            collection_name=index_name
                        ).get("enable_dynamic_field", False)
                    )
                    if is_vector_document_store(store)
                    else True
                )

        if existence_check_mode == ExistenceCheckMode.IGNORE_EXISTING:
            existing = set()
            existing_sources = set()
            ambiguous_sources = set()
            candidate_ids = [doc.id for doc in documents if doc.id is not None]
            # Media embedders can generate physical row IDs while retaining the
            # upload ID as source_id. Precomputed rows and canonical camera views
            # keep their row IDs; their source_id is only caller provenance.
            source_ids = [
                doc.id
                for doc in documents
                if doc.id is not None
                and camera_config is None
                and not isinstance(doc, DocumentUploadEmbedding)
            ]
            if candidate_ids:
                for store in stores:
                    if is_vector_document_store(store):
                        # Only preflight reads override consistency. A successful
                        # earlier upload must be visible even on Bounded collections.
                        options = (
                            {"consistency_level": "Strong"}
                            if backend_for_store(store) == "milvus"
                            else {}
                        )
                        if not is_pyramidal:
                            existing.update(
                                store.get_existing_ids(
                                    index_name, candidate_ids, **options
                                )
                            )
                        if source_ids:
                            # Milvus can rewrite OR-ed source IDs to string IN;
                            # disable the known lossy JSON-statistics plan here.
                            source_options = (
                                {**options, "use_json_stats": False}
                                if backend_for_store(store) == "milvus"
                                else options
                            )
                            source_filter = source_windows_filter(source_ids)
                            if identity_capabilities.get(id(store), False):
                                source_filter["conditions"].extend(
                                    {
                                        "field": f"meta.{UPLOAD_IDENTITY}",
                                        "operator": "==",
                                        "value": RAW_IDENTITY_PREFIX + source_id,
                                    }
                                    for source_id in source_ids
                                )
                            matches = store.filter_documents(
                                index_name,
                                filters=source_filter,
                                **source_options,
                            )
                            for match in matches:
                                identity = match.meta.get(UPLOAD_IDENTITY)
                                if is_pyramidal:
                                    existing_sources.add(match.meta.get("source_id"))
                                elif (
                                    isinstance(identity, str)
                                    and identity.startswith(RAW_IDENTITY_PREFIX)
                                    and len(identity) > len(RAW_IDENTITY_PREFIX)
                                ):
                                    existing_sources.add(
                                        identity[len(RAW_IDENTITY_PREFIX) :]
                                    )
                                elif identity != PRECOMPUTED_IDENTITY:
                                    # Historical, strict-schema and direct-import
                                    # aliases cannot prove raw versus vector origin.
                                    ambiguous_sources.add(match.meta.get("source_id"))
                    else:
                        matches = store.filter_documents(
                            filters=source_windows_filter(candidate_ids)
                        )
                        existing.update(doc.meta.get("source_id") for doc in matches)
            ambiguous_sources.intersection_update(source_ids)
            ambiguous_sources.difference_update(existing, existing_sources)
            if ambiguous_sources:
                raise HTTPException(
                    422,
                    "ignore_existing cannot determine whether "
                    f"{len(ambiguous_sources)} raw upload(s) were already indexed: "
                    "matching source_id rows lack a trusted upload identity. "
                    "No documents were changed. Inspect the matching rows and resolve "
                    "the alias conflict or use a distinct upload ID.",
                )
            documents = [
                doc
                for doc in documents
                if doc.id is None
                or (
                    doc.id not in existing
                    and (
                        camera_config is not None
                        or isinstance(doc, DocumentUploadEmbedding)
                        or doc.id not in existing_sources
                    )
                )
            ]
            if not documents:
                return DocumentResponse(documents=[])

        validate_document_uploads(index_pipeline, index_name, documents)

        # Finish URL validation/downloads before replacing existing documents.
        # Rejected imports must not delete the previously indexed document.
        with ThreadPoolExecutor(max_workers=min(8, max(1, len(documents)))) as executor:
            haystack_docs = list(executor.map(_convert_to_haystack_document, documents))
        if identity_capabilities and all(identity_capabilities.values()):
            for document in haystack_docs:
                document.meta[UPLOAD_IDENTITY] = (
                    PRECOMPUTED_IDENTITY
                    if document.embedding is not None
                    else RAW_IDENTITY_PREFIX + document.id
                )

        from src.visual_search.common.pipelines import caption_publication_context

        inputs = get_pipeline_by_collection(collection).index_pipeline_inputs
        # Keep existence checks, deletion and the completed pipeline write together,
        # including source-window replacement inside the pyramidal writer. Waiting
        # happens in the ingestion worker, never on the API event loop. Publish
        # caption text before releasing the document replacement lock.
        if existence_check_mode != ExistenceCheckMode.IGNORE_EXISTING:
            upload_locks.enter_context(
                document_replacement_lock(index_name, haystack_docs)
            )
        with caption_publication_context(
            index_pipeline, inputs, haystack_docs, collection.id
        ) as caption_stores:
            # Delete existing documents in Haystack document stores if IDs specified
            # Note: there's a DuplicatePolicy defined in haystack, which is also a param for `write_documents`
            # so ideally we want to use that enum, and move this logic into the document store,
            # one problem is there is no `CHECK_WITH_TIMEOUT` enum value in DuplicatePolicy
            existing_ids = [
                document.id for document in documents if document.id is not None
            ]
            if existing_ids and not is_pyramidal:
                if existence_check_mode in (
                    ExistenceCheckMode.SKIP,
                    ExistenceCheckMode.IGNORE_EXISTING,
                ):
                    logger.info(
                        f"Skipped checking existence for {len(existing_ids)} documents"
                    )
                else:
                    timeout = None
                    if existence_check_mode == ExistenceCheckMode.CHECK_WITH_TIMEOUT:
                        timeout = 5.0
                        logger.info(
                            f"Checking existence for {len(existing_ids)} documents with {timeout}s timeout"
                        )
                    for document_store in get_document_stores(index_pipeline):
                        delete_existing_docs(
                            document_store, index_name, existing_ids, timeout=timeout
                        )

            # Track video processing metrics
            video_docs_count = sum(
                1
                for doc in documents
                if isinstance(doc, DocumentUploadUrl)
                and doc.mime_type.value.startswith("video/")
            )

            if video_docs_count > 0:
                logger.info(
                    f"Forwarding {video_docs_count} video document URLs to cosmos-embed"
                )

            logger.info(
                f"Processing {len(documents)} documents with cosmos-embed pipeline"
            )

            # Index Haystack documents
            resp_docs = _index_haystack_documents(
                collection,
                pipeline,
                haystack_docs,
                caption_stores=caption_stores,
                **(
                    {"canonical_camera_metadata": True}
                    if camera_config is not None
                    else {}
                ),
            )
        return DocumentResponse(
            documents=resp_docs,
            caption_publication_pending=any(
                store.pending for store in caption_stores.values()
            ),
        )


@router.delete(
    "/collections/{collection_id}/documents/{document_id}",
    responses={
        200: {"description": "Document successfully deleted."},
        204: {"description": "Document successfully deleted, no content returned."},
        404: {"description": "Document or collection does not exist."},
        422: {"description": "Unable to delete document, invalid parameters provided."},
    },
    tags=["Document Indexing"],
    summary="Remove a document from the collection",
    response_model_by_alias=True,
    operation_id="delete_document",
)
def delete_document(
    document_id: Annotated[
        DocumentId,
        Path(
            description=(
                "Document ID as supplied at upload; at most 255 UTF-8 bytes. "
                "Percent-encode it in the URL."
            ),
            json_schema_extra=DOCUMENT_ID_SCHEMA_EXTRA,
        ),
    ],
    collection: Collection = GetCollectionModel,
    pipeline: EnabledPipeline = GetPipeline,
) -> DeleteResponse:
    # todo: revalidate that collection.pipeline is still configured for this instance
    #  of the service. if it's not, the collection is useless.
    index_pipeline: HaystackPipeline = get_pipeline_by_collection(
        collection
    ).index_pipeline

    with caption_mutation_context(collection.id) as caption_scopes:
        return _delete_document_locked(
            collection, document_id, index_pipeline, caption_scopes
        )


def _delete_document_locked(collection, document_id, index_pipeline, caption_scopes):
    cancelled_ids = {str(document_id)}
    any_retrieved_docs = False
    document_store_found = False
    index_name = create_safe_name(collection.id)
    for document_store in get_document_stores(index_pipeline):
        document_store_found = True

        # First try to find document by source_id (original API-provided ID)
        filters = {"field": "meta.source_id", "operator": "==", "value": document_id}
        if is_vector_document_store(document_store):
            retrieved_documents = document_store.filter_documents(
                collection_name=index_name,
                filters=filters,
            )
        else:
            retrieved_documents = document_store.filter_documents(filters=filters)

        # If not found by source_id, try to find by actual document ID (Milvus-generated UUID from UI)
        if len(retrieved_documents) == 0:
            if is_vector_document_store(document_store):
                # For Milvus, try direct deletion by document ID
                try:
                    # Check if document exists by attempting to retrieve it directly
                    filters_by_id = {
                        "field": "id",
                        "operator": "==",
                        "value": document_id,
                    }
                    retrieved_documents = document_store.filter_documents(
                        collection_name=index_name,
                        filters=filters_by_id,
                    )
                except Exception as e:
                    logger.debug(f"Could not find document by ID {document_id}: {e}")
                    retrieved_documents = []
            else:
                # For other document stores, try filtering by document ID
                try:
                    filters_by_id = {
                        "field": "id",
                        "operator": "==",
                        "value": document_id,
                    }
                    retrieved_documents = document_store.filter_documents(
                        filters=filters_by_id
                    )
                except Exception as e:
                    logger.debug(f"Could not find document by ID {document_id}: {e}")
                    retrieved_documents = []

        if collection.pipeline == PYRAMIDAL_PIPELINE:
            # Parent IDs are public search identities. Also accept old window IDs.
            if not retrieved_documents:
                parent_filter = {
                    "field": "meta.parent_clip_id",
                    "operator": "==",
                    "value": document_id,
                }
                kwargs = {"filters": parent_filter}
                if is_vector_document_store(document_store):
                    kwargs["collection_name"] = index_name
                retrieved_documents = document_store.filter_documents(**kwargs)
            if retrieved_documents:
                source_ids = list(
                    {
                        doc.meta.get("source_id")
                        for doc in retrieved_documents
                        if doc.meta.get("source_id")
                    }
                )
                if source_ids:
                    kwargs = {"filters": source_windows_filter(source_ids)}
                    if is_vector_document_store(document_store):
                        kwargs["collection_name"] = index_name
                    retrieved_documents = document_store.filter_documents(**kwargs)

        if len(retrieved_documents) > 0:
            any_retrieved_docs = True
            cancelled_ids.update(str(doc.id) for doc in retrieved_documents)
            if is_vector_document_store(document_store):
                document_store.delete_documents(
                    collection_name=index_name,
                    document_ids=[document.id for document in retrieved_documents],
                )
            else:
                document_store.delete_documents(
                    document_ids=[document.id for document in retrieved_documents]
                )

    if not document_store_found:
        raise HTTPException(
            status_code=HTTPStatus.NOT_IMPLEMENTED,
            detail=(f"Document Store Not Found in Pipeline: '{collection.pipeline}'"),
        )

    if not any_retrieved_docs:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Document ID '{document_id}' Not Found "
                f"in any Document Stores in the Pipeline '{collection.pipeline}' "
                f"(searched both by source_id and document id)"
            ),
        )

    for scope in caption_scopes.values():
        scope.cancel_publications(cancelled_ids)
    return DeleteResponse(id=document_id, deleted_at=datetime.utcnow())


@router.delete(
    "/collections/{collection_id}/documents",
    responses={
        200: {"description": "Documents successfully deleted."},
        204: {"description": "Documents successfully deleted, no content returned."},
        404: {"description": "Document or collection does not exist."},
        422: {"description": "Unable to delete document, invalid parameters provided."},
    },
    tags=["Document Indexing"],
    summary="Removes list of documents from the collection",
    response_model_by_alias=True,
    operation_id="delete_documents_by_filter",
)
def delete_documents_by_filter(
    collection: Collection = GetCollectionModel,
    pipeline: EnabledPipeline = GetPipeline,
    filters: Dict[str, Any] = Body(
        default={},
        examples=[{"field": "session_id", "operator": "in", "value": ["a", "b"]}],
        description='Extra pre-filters, for example {"field": "session_id", "operator": "in", "value": ["a", "b"]}',  # noqa
    ),
) -> DeleteResponse:
    validate_search_filter(filters)

    index_pipeline: HaystackPipeline = get_pipeline_by_collection(
        collection
    ).index_pipeline

    with caption_mutation_context(collection.id) as caption_scopes:
        return _delete_documents_by_filter_locked(
            collection, filters, index_pipeline, caption_scopes
        )


def _delete_documents_by_filter_locked(
    collection, filters, index_pipeline, caption_scopes
):
    any_retrieved_docs = False
    document_store_found = False
    index_name = create_safe_name(collection.id)
    for document_store in get_document_stores(index_pipeline):
        document_store_found = True
        if is_vector_document_store(document_store):
            deleted_documents = document_store.delete_documents_by_filter(
                collection_name=index_name, filters=filters
            )
        else:
            deleted_documents = document_store.delete_documents_by_filter(
                filters=filters
            )

        if deleted_documents > 0:
            any_retrieved_docs = True

    if not document_store_found:
        raise HTTPException(
            status_code=HTTPStatus.NOT_IMPLEMENTED,
            detail=(f"Document Store Not Found in Pipeline: '{collection.pipeline}'"),
        )

    if not any_retrieved_docs:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No Documents Found with this filter "
                f"in any Document Stores in the Pipeline '{collection.pipeline}'"
            ),
        )

    # An unfiltered delete intentionally abandons every prepared caption.
    # Narrow filters retain ambiguous intents: replay verifies surviving rows
    # and their protected indexed_at version before publishing anything.
    if not filters:
        for scope in caption_scopes.values():
            scope.cancel_publications()
    return DeleteResponse(
        message=f"{deleted_documents} Documents deleted successfully.",
        deleted_at=datetime.utcnow(),
    )


def _index_haystack_documents(
    collection: Collection,
    pipeline: EnabledPipeline,
    haystack_documents: List[HaystackDocument],
    *,
    canonical_camera_metadata: bool = False,
    caption_stores: Optional[Dict[str, Any]] = None,
) -> List[Document]:
    """Add a document for indexing according to chunking strategy defined for
    collection."""
    # todo: revalidate that collection.pipeline is still configured for this instance
    #  of the service. if it's not, the collection is useless.
    index_pipeline: HaystackPipeline = get_pipeline_by_collection(
        collection
    ).index_pipeline
    index_pipeline_inputs = get_pipeline_by_collection(collection).index_pipeline_inputs

    index_name = create_safe_name(collection.id)

    t1 = time.time()

    camera_config = get_multicamera_config(collection)
    extra_inputs = {}
    if collection.pipeline == PYRAMIDAL_PIPELINE:
        extra_inputs["temporal_pyramid"] = temporal_pyramid_for_collection(collection)
    if camera_config is not None:
        try:
            haystack_documents = normalize_multicamera_documents(
                haystack_documents,
                camera_config,
                canonical=canonical_camera_metadata,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        # Input mappings were resolved before duplicate deletion. Conversion may
        # replace fields such as source_url or mime_type, so the embedder must
        # consume the canonical identity rather than reading those mappings again.
        extra_inputs["multicamera_config"] = {
            **camera_config.model_dump(),
            "clip_id_field": "clip_id",
            "camera_view_field": "camera_view",
        }

    # Validate the normalized response before writing, and keep writer metadata intact.
    resp_docs = []
    for haystack_document in haystack_documents:
        metadata = dict(haystack_document.meta)
        mime_type = metadata.pop("mime_type", "")
        indexed_at = metadata.pop("indexed_at", datetime.utcnow().isoformat())
        resp_docs.append(
            Document(
                id=haystack_document.id,
                content=haystack_document.content or "",
                indexed_at=indexed_at,
                dataset_id=(
                    metadata.get("_dataset_id")
                    if isinstance(metadata.get("_dataset_id"), str)
                    else None
                ),
                metadata=metadata,
                mime_type=mime_type,
            )
        )

    from src.visual_search.common import pipelines as _pipelines

    _pipelines.run_index_pipeline(
        index_pipeline=index_pipeline,
        index_pipeline_inputs=index_pipeline_inputs,
        collection_id=collection.id,
        caption_stores=caption_stores,
        documents=haystack_documents,
        index_name=index_name,
        **extra_inputs,
    )

    t2 = time.time()
    logger.debug(f"index_document    run_index_pipeline    {index_name}    {t2-t1}s")

    return resp_docs


def flatten_dict(dictionary: Dict, parent_key: str = "", sep: str = "_") -> Dict:
    items: List[Any] = []
    for key, value in dictionary.items():
        new_key = f"{parent_key}{sep}{key}" if parent_key else key
        if isinstance(value, dict):
            items.extend(flatten_dict(value, new_key, sep=sep).items())
        else:
            if not isinstance(value, str):
                value = str(value)
            items.append((new_key, value))

    return dict(items)


def delete_existing_docs(
    document_store,
    index_name: str,
    candidate_ids: List,
    timeout: Optional[float] = None,
):
    """
    using a more performant method to query existing ids
    """
    if is_vector_document_store(document_store):
        existing_ids = document_store.get_existing_ids(
            collection_name=index_name,
            ids=candidate_ids,
            timeout=timeout,
        )
        if len(existing_ids) > 0:
            logger.info(f"deleting existing docs {len(existing_ids)}")
            document_store.delete_documents(
                collection_name=index_name, document_ids=existing_ids
            )
        return

    retrieved_documents = document_store.filter_documents(
        {
            "field": "meta.source_id",
            "operator": "in",
            "value": candidate_ids,
        }
    )
    if len(retrieved_documents) > 0:
        document_store.delete_documents(
            document_ids=[document.id for document in retrieved_documents]
        )


def create_ids(df: pd.DataFrame, id_cols: Optional[List[str]]) -> pa.Array:
    """
    Creates a pyarrow array of hashed string IDs based on the specified columns in the dataframe.

    Parameters:
    - df (pd.DataFrame): The input dataframe.
    - id_cols (list): Optional list of column names to be used for generating the IDs.

    Returns:
    - pa.Array: A pyarrow array of string IDs.
    """

    if not id_cols:
        ids = (str(uuid4()) for _ in range(len(df)))
    else:

        def generate_id(row: pd.Series) -> str:
            assert id_cols is not None
            id_str = "_".join([str(row[col]) for col in id_cols])
            if len(id_cols) > 1:
                return sha256(id_str.encode("utf-8")).hexdigest()
            return id_str

        ids = df.apply(generate_id, axis=1)
    return pa.array(ids, type=pa.string())


def _generate_meta_json(row: pd.Series) -> str:
    return json.dumps(row.to_dict())


def create_meta(
    df: pd.DataFrame,
    metadata_cols: List[str],
    fillna: bool,
    metadata_config: MetadataConfig,
) -> Dict[str, pa.Array]:
    """
    Creates a pyarrow dict based on the specified metadata columns in the dataframe.

    Parameters:
    - df (pd.DataFrame): The input dataframe.
    - metadata_cols (list): A list of column names to be used for generating the metadata.
    - fillna: whether to fill metadata that is NaN.
    - metadata_config: collection metadata configuration.

    Returns:
    - Dict[str, pa.Array]: A dict of pyarrow arrays for metadata.
    """

    try:
        reject_upload_identity({name: None for name in metadata_cols})
        if "$meta" in metadata_cols:
            for value in df["$meta"]:
                reject_upload_identity({"$meta": value})
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    expected_fields = {field.name for field in metadata_config.fields}
    for field in expected_fields:
        if field not in metadata_cols:
            raise HTTPException(
                status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
                detail=f"Collection requires {field} metadata field, have {metadata_cols}",
            )

    dynamic_fields = set(metadata_cols) - expected_fields
    if dynamic_fields and not metadata_config.allow_dynamic_schema:
        raise HTTPException(
            status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
            detail=f"Collection has dynamic schema disabled. Expected {expected_fields} fields, but got {dynamic_fields} extra.",
        )

    metadata_dict: Dict[str, pa.Array] = {}
    if dynamic_fields:
        dynamic_metadata = df[list(dynamic_fields)]
        if fillna:
            dynamic_metadata = dynamic_metadata.fillna(0.0)
        metadata_dict["$meta"] = pa.array(
            dynamic_metadata.apply(_generate_meta_json, axis=1), type=pa.string()
        )

    for field in metadata_config.fields:
        metadata_dict[field.name] = pa.array(
            df[field.name],
            type=field.to_pyarrow_type(),
        )
    return metadata_dict


def create_embeddings(df: pd.DataFrame, embeddings_col: str) -> pa.Array:
    """
    Creates a pyarrow array of embeddings based on the specified embeddings column in the dataframe.

    Parameters:
    - df (pd.DataFrame): The input dataframe.
    - embeddings_col (str): The name of the column containing the embeddings.

    Returns:
    - pa.Array: A pyarrow array of embeddings, where each embedding is a list of floats.
    """
    return pa.array(df[embeddings_col], pa.list_(pa.float32()))


def create_parquet_table(
    df: pd.DataFrame,
    id_cols: Optional[List[str]],
    embeddings_col: str,
    metadata_cols: List[str],
    fillna: bool,
    metadata_config: MetadataConfig,
) -> pa.Table:
    """
    Creates a Parquet table from a dataframe using specified columns for IDs, embeddings, and metadata.

    Parameters:
    - df (pd.DataFrame): The input dataframe.
    - id_cols (list): Optional list of column names to be used for generating the IDs.
    - embeddings_col (str): The name of the column containing the embeddings.
    - metadata_cols (list): A list of column names to be used for generating the metadata JSON.
    - fillna (bool): whether to fill NaN in metadata (Milvus does not accept NaN).
    - metadata_config: collection metadata configuration.

    Returns:
    - pa.Table: An Apache Arrow table ready for Parquet conversion.
    """

    data = create_meta(df, metadata_cols, fillna, metadata_config)
    data["id"] = create_ids(df, id_cols)
    data["embedding"] = create_embeddings(df, embeddings_col)
    return pa.Table.from_pydict(data)
