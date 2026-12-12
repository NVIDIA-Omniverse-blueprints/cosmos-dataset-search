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

"""Endpoint to train a collection of search refinement models."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from threading import BoundedSemaphore
from typing import List, Tuple, Union

from fastapi import APIRouter, Body, Depends, HTTPException

from src.haystack.components.vector_store import is_vector_document_store
from src.models.linear_classifier.model import (
    ClassifierTrainingInputError,
    run_linear_classifier_training,
)

from ...common.apis.collections import pipeline_handler
from ...common.db_models import get_collections, list_collections
from ...common.models import (
    EmbeddingQuery,
    LinearClassifierResponse,
    LinearProbeResponse,
    SearchRefinementMode,
    SearchRefinementRequest,
)
from ...common.openapi_contract import HTTPErrorResponse
from ...common.pipelines import get_document_stores, run_linear_probe_pipeline
from ...common.pyramidal_search import (
    clip_identity_filter,
    labelled_clip_documents,
    resolve_clip_labels,
)
from ...logger import logger
from .document_indexing import create_safe_name

router = APIRouter()

# Keep native reads and CPU fitting off the event loop without allowing an
# unbounded queue of fits. The slot belongs to the native future, so cancelling
# an HTTP request cannot admit another fit while its training is still running.
_TRAINING_EXECUTOR = ThreadPoolExecutor(
    max_workers=1, thread_name_prefix="search-refinement"
)
_TRAINING_SLOTS = BoundedSemaphore(1)


@router.post(
    "/search_refinement/train",
    responses={
        200: {"description": "Train a model."},
        400: {"description": "Invalid input (e.g., missing values)."},
        422: {"description": "Invalid parameters."},
        404: {"description": "Collection does not exist."},
        501: {"description": "Model_type not implemented."},
        503: {
            "description": "This API worker is already training a model; retry later.",
            "model": HTTPErrorResponse,
            "headers": {
                "Retry-After": {
                    "description": "Suggested delay in seconds before retrying.",
                    "schema": {"type": "string", "example": "1"},
                }
            },
        },
    },
    tags=["SearchRefinement"],
    summary="""Train a model.""",
    operation_id="train",
)
async def train(
    search_refinement_request: SearchRefinementRequest = Body(
        ...,
        description="",
        example={
            "model_type": "linear_probe",
            "grounding_queries": [
                {
                    "text": "picture of a cat",
                }
            ],
            "labels": [
                {
                    "collection_name": "d51c9157-e6c5-46cf-9b29-1dd7a9a1febe",
                    "labelled_documents": {
                        "f0bdff82-4b90-4776-82dd-54f130861dfc": True,
                        "0f2334a1-2a08-4e77-9c14-2e906dce6e4c": False,
                        "7ee38ccf-9e59-4f72-a4c7-062a2bf35a58": True,
                        "8c7fe178-707b-47ec-9ddf-c8e4df07be4c": False,
                    },
                }
            ],
            "regularization_strength": 0.05,
        },
    ),
) -> Union[LinearProbeResponse, LinearClassifierResponse]:
    """
    The search refinement endpoint learns an optimal query.

    The inputs are:
    1. grounding queries, which will be embedded by the appropriate pipeline (e.g. by some text or video embedders).
    2. lists of document IDs in various collections with binary labels, defining good (`True`) or bad (`False`) retrievals examples.

    if model_type == SearchRefinementMode.LINEAR_PROBE:
        A linear regression model with weights of same dimension as the embeddings will be initialized.
        The embedded queries will be used as regularization for the model weights, while the labels
        will be used to calculate the binary classification loss.
        The optimized linear regression model's weights are equivalent to an optimized retrieval query.

    elif model_type == SearchRefinementMode.LINEAR_CLASSIFIER:
        A linear regression model with weights of same dimension, along with a bias/intercept term will be initialized.
        The labelled embeddings will be used to train a model with the regular L2 regularization.
        This model can be used within the `filtering_models` haystack component.

    One operation from this endpoint runs per API worker. Concurrent requests receive 503
    with Retry-After while the worker's current training finishes.
    """
    slots = _TRAINING_SLOTS
    if not slots.acquire(blocking=False):
        raise HTTPException(
            status_code=503,
            detail="Search refinement training is busy; retry later.",
            headers={"Retry-After": "1"},
        )
    try:
        future = _TRAINING_EXECUTOR.submit(
            copy_context().run, _train_sync, search_refinement_request
        )
    except BaseException:
        slots.release()
        raise
    future.add_done_callback(lambda _: slots.release())
    return await asyncio.wrap_future(future)


def _train_sync(
    search_refinement_request: SearchRefinementRequest,
) -> Union[LinearProbeResponse, LinearClassifierResponse]:
    """Run the complete blocking storage/pipeline/training path in one worker."""

    # Gather the collections that will be used by the pipeline
    collection_ids = [
        labelled_docs.collection_name
        for labelled_docs in search_refinement_request.labels
    ]
    # get_collections returns one Collection even for a list argument. Resolve
    # every requested ID separately so missing IDs retain the registry's 404.
    collections = [get_collections(collection_id) for collection_id in collection_ids]
    logger.debug("Resolved %d collections for search refinement", len(collections))

    # Check that collections have the same pipeline type
    pipeline_types = set(collection.pipeline for collection in collections)
    if len(pipeline_types) > 1:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Requested collections {collection_ids} come from mixed pipelines {pipeline_types}. "
                "This is not supported."
            ),
        )

    # Fetch pipeline (can use any collection as they are all the same)
    pipeline = pipeline_handler(collections[0])
    document_stores = get_document_stores(pipeline.query_pipeline)
    if len(document_stores) != 1:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Expected a single document store in requested pipeline {pipeline_types}. "
                f"Got {document_stores}. "
            ),
        )
    document_store = document_stores[0]
    is_pyramidal = "cosmos_pyramidal" in collections[0].pipeline

    # Extract embeddings from labelled documents
    labelled_embeddings: List[Tuple[List[float], bool]] = []
    index_name = ""
    for docs in search_refinement_request.labels:
        index_name = create_safe_name(docs.collection_name)

        labels = docs.labelled_documents
        filters = {
            "field": "meta.id",
            "operator": "in",
            "value": list(labels),
        }
        if is_pyramidal:
            try:
                labels = resolve_clip_labels(document_store, index_name, labels)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            filters = clip_identity_filter(labels)
        if is_vector_document_store(document_store):
            retrieved_documents = document_store.filter_documents(
                collection_name=index_name,
                filters=filters,
                return_embedding=True,
            )
        else:
            retrieved_documents = document_store.filter_documents(
                filters=filters, return_embedding=True
            )

        if is_pyramidal:
            retrieved_documents = labelled_clip_documents(retrieved_documents, labels)

        if len(retrieved_documents) != len(labels):
            missing_docs = labels.keys() - set(doc.id for doc in retrieved_documents)
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Requested documents {missing_docs} do not exists in collection {docs.collection_name}"
                ),
            )

        for doc in retrieved_documents:
            labelled_embeddings.append((doc.embedding, labels[doc.id]))

    logger.debug(f"Extracted {len(labelled_embeddings)} embeddings")

    # Pipe data through linear probe pipeline
    if search_refinement_request.model_type == SearchRefinementMode.LINEAR_PROBE:
        # The actual selected documents are authoritative for both Milvus and
        # LanceDB, including older collections with a different configured size.
        dimensions = {len(embedding) for embedding, _ in labelled_embeddings}
        if len(dimensions) != 1:
            raise HTTPException(
                status_code=422,
                detail="Labelled documents must have matching embedding dimensions.",
            )
        expected_dimension = dimensions.pop()
        for query in search_refinement_request.grounding_queries:
            if (
                isinstance(query, EmbeddingQuery)
                and len(query.embedding) != expected_dimension
            ):
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"Grounding embedding dimension {len(query.embedding)} does not match "
                        f"the labelled collection dimension {expected_dimension}."
                    ),
                )
        learnt_queries = run_linear_probe_pipeline(
            query_pipeline=pipeline.query_pipeline,
            query_pipeline_inputs=pipeline.query_pipeline_inputs,
            query=search_refinement_request.grounding_queries,
            subgraph_output_names=["query_learner"],
            labelled_embeddings=labelled_embeddings,
            regularization_strength=search_refinement_request.regularization_strength,
        )

        response = LinearProbeResponse(
            queries=[EmbeddingQuery(embedding=tuple(emb)) for emb in learnt_queries]
        )

    elif search_refinement_request.model_type == SearchRefinementMode.LINEAR_CLASSIFIER:
        try:
            _, weights = run_linear_classifier_training(
                labelled_embeddings=labelled_embeddings
            )
        except ClassifierTrainingInputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        response = LinearClassifierResponse(weights=weights)

    else:
        raise HTTPException(
            status_code=501,
            detail=(
                f'Requested model_type "{search_refinement_request.model_type}" is not implemented, choose from: {[model_type.value for model_type in SearchRefinementMode]}'
            ),
        )

    return response
