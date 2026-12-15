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

"""Endpoints to train and manage per-collection classifiers."""

import random
from datetime import datetime
from typing import List, Optional, Tuple

from fastapi import APIRouter, Body, Depends, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator

from src.haystack.components.vector_store import is_vector_document_store
from src.models.linear_classifier.model import (
    ClassifierTrainingInputError,
    run_linear_classifier_training,
)

from ...common.annotations_store import AnnotationsStore
from ...common.apis.collections import GetCollectionModel, GetPipeline, pipeline_handler
from ...common.downloads import attachment_content_disposition
from ...common.models import Collection
from ...common.openapi_contract import ClassifierExportResponse, error_responses
from ...common.pipelines import get_document_stores
from ...common.pyramidal_search import (
    clip_identity,
    clip_identity_filter,
    labelled_clip_documents,
    resolve_clip_labels,
)
from ...logger import logger
from .document_indexing import create_safe_name

router = APIRouter()


def get_store() -> AnnotationsStore:
    """Delegates to the singleton AnnotationsStore in the annotations API.

    Per-request instantiation runs DDL on every call; the singleton
    avoids that and prevents Postgres connection exhaustion.
    """
    from src.visual_search.v1.apis.annotations import get_store as _get_store

    return _get_store()


N_RANDOM_NEGATIVES = 100


class ClassifierTrainRequest(BaseModel):
    positive_label: str = Field(
        description="Label with at least two usable positive document embeddings."
    )
    negative_label: Optional[str] = Field(
        default=None,
        description="Label with at least two usable negative embeddings. "
        "When omitted, sample collection documents excluding the positive IDs; "
        "other labelled documents remain eligible.",
    )
    n_random_negatives: Optional[int] = Field(
        default=None,
        ge=2,
        description="Maximum negative sample count, for both explicit negative labels "
        "and implicit collection sampling. Omitted or null uses 100. Implicit sampling "
        "uses a pool of at most 100000 collection IDs excluding positive IDs. "
        "Training requires at least two usable embeddings "
        "in each class, and returns 422 if the collection cannot supply them.",
    )
    name: Optional[str] = (
        None  # Custom classifier name; defaults to positive_label if omitted
    )
    project_id: Optional[str] = None

    @validator("positive_label", "negative_label", "name")
    def reject_blank_identifiers(cls, value):
        if value is not None and not value.strip():
            raise ValueError("Classifier names and labels must not be blank.")
        return value


class ClassifierInfo(BaseModel):
    label: str
    collection_id: str
    trained_at: datetime


class ClassifierListResponse(BaseModel):
    classifiers: List[ClassifierInfo]


class ClassifierDeleteResponse(BaseModel):
    deleted: bool


@router.post(
    "/collections/{collection_id}/classifiers",
    responses={
        200: {"description": "Classifier trained and saved."},
        400: {"description": "Invalid input."},
        404: {"description": "Collection or annotated documents not found."},
        422: {"description": "Not enough labelled examples to train."},
    },
    tags=["Classifiers"],
    summary="Train and save a classifier for a label",
    operation_id="train_classifier",
)
async def train_classifier(
    collection: Collection = GetCollectionModel,
    pipeline=GetPipeline,
    request: ClassifierTrainRequest = Body(...),
    store: AnnotationsStore = Depends(get_store),
) -> ClassifierInfo:
    """Train a logistic regression classifier from annotated documents and save it."""
    project_ids = [request.project_id] if request.project_id else None
    positive_ids = store.get_document_ids_for_labels(
        collection.id,
        [request.positive_label],
        project_ids=project_ids,
    )

    if not positive_ids:
        raise HTTPException(
            status_code=422,
            detail=f"No documents annotated with positive label '{request.positive_label}'.",
        )

    document_stores = get_document_stores(pipeline.query_pipeline)
    if len(document_stores) != 1:
        raise HTTPException(
            status_code=422,
            detail=f"Expected a single document store in pipeline. Got {document_stores}.",
        )
    document_store = document_stores[0]
    index_name = create_safe_name(collection.id)
    is_pyramidal = "cosmos_pyramidal" in collection.pipeline
    if is_pyramidal:
        try:
            positive_ids = sorted(
                resolve_clip_labels(
                    document_store, index_name, dict.fromkeys(positive_ids, True)
                )
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    n_negatives = (
        request.n_random_negatives
        if request.n_random_negatives is not None
        else N_RANDOM_NEGATIVES
    )

    # Resolve negative IDs: explicit label or random sample from the collection
    if request.negative_label:
        all_negative_ids = store.get_document_ids_for_labels(
            collection.id,
            [request.negative_label],
            project_ids=project_ids,
        )
        if is_pyramidal:
            try:
                all_negative_ids = sorted(
                    resolve_clip_labels(
                        document_store,
                        index_name,
                        dict.fromkeys(all_negative_ids, False),
                    )
                )
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            if set(all_negative_ids) & set(positive_ids):
                raise HTTPException(
                    status_code=422,
                    detail="The same clip has both positive and negative labels.",
                )
        if set(all_negative_ids) & set(positive_ids):
            raise HTTPException(
                status_code=422,
                detail="The same document has both positive and negative labels.",
            )
        if not all_negative_ids:
            raise HTTPException(
                status_code=422,
                detail=f"No documents annotated with negative label '{request.negative_label}'.",
            )
        negative_ids = random.sample(
            all_negative_ids, min(n_negatives, len(all_negative_ids))
        )
    else:
        # Sample random IDs from the collection excluding positives.
        # Cap the negative-sampling pool to avoid loading entire collection into memory.
        # 100k IDs is sufficient for n_negatives up to ~10k while keeping memory bounded.
        # Milvus rejects a single query() with (offset+limit) > 16384, so we must
        # paginate via query_iterator() to reach NEGATIVE_POOL_LIMIT.
        NEGATIVE_POOL_LIMIT = 100_000
        MILVUS_QUERY_BATCH = 16_000  # safely under Milvus max query window of 16384
        if is_vector_document_store(document_store):
            all_ids_in_collection: List[str] = []
            iterator = document_store.client.query_iterator(
                collection_name=index_name,
                filter="id != ''",
                output_fields=["id", "parent_clip_id"] if is_pyramidal else ["id"],
                batch_size=MILVUS_QUERY_BATCH,
                limit=NEGATIVE_POOL_LIMIT,
                using=document_store.client._using,
            )
            try:
                while True:
                    batch = iterator.next()
                    if not batch:
                        break
                    all_ids_in_collection.extend(
                        (
                            (r.get("parent_clip_id") or r["id"])
                            if is_pyramidal
                            else r["id"]
                        )
                        for r in batch
                    )
                    if len(all_ids_in_collection) >= NEGATIVE_POOL_LIMIT:
                        break
            finally:
                iterator.close()
        else:
            all_ids_in_collection = [
                clip_identity(doc) if is_pyramidal else doc.id
                for doc in document_store.filter_documents(
                    filters={"field": "id", "operator": "!=", "value": ""}
                )[:NEGATIVE_POOL_LIMIT]
            ]
        pool = list(set(all_ids_in_collection) - set(positive_ids))
        if not pool:
            raise HTTPException(
                status_code=422,
                detail="No other documents in the collection to use as implicit negatives.",
            )
        negative_ids = random.sample(pool, min(n_negatives, len(pool)))

    if set(positive_ids) & set(negative_ids):
        raise HTTPException(
            status_code=422,
            detail="The same document has both positive and negative labels.",
        )

    all_ids = list(set(positive_ids) | set(negative_ids))
    labelled: dict[str, bool] = {doc_id: True for doc_id in positive_ids}
    labelled.update({doc_id: False for doc_id in negative_ids})

    filters = (
        clip_identity_filter(all_ids)
        if is_pyramidal
        else {"field": "meta.id", "operator": "in", "value": all_ids}
    )

    if is_vector_document_store(document_store):
        docs = document_store.filter_documents(
            collection_name=index_name, filters=filters, return_embedding=True
        )
    else:
        docs = document_store.filter_documents(filters=filters, return_embedding=True)

    if is_pyramidal:
        docs = labelled_clip_documents(docs, all_ids)

    usable_ids = {doc.id for doc in docs if doc.embedding is not None}
    if set(labelled) - usable_ids:
        raise HTTPException(
            status_code=422,
            detail="Could not retrieve embeddings for all labelled documents.",
        )

    labelled_embeddings: List[Tuple[List[float], bool]] = [
        (doc.embedding, labelled[doc.id])
        for doc in docs
        if doc.id in labelled and doc.embedding is not None
    ]

    if len(labelled_embeddings) < 2:
        raise HTTPException(
            status_code=422,
            detail="Need at least 2 documents with embeddings to train a classifier.",
        )

    try:
        _, weights = run_linear_classifier_training(
            labelled_embeddings=labelled_embeddings
        )
    except ClassifierTrainingInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    classifier_name = (request.name or request.positive_label).strip()
    row = store.save_classifier(
        collection_id=collection.id,
        label=classifier_name,
        coef=weights.coef,
        intercept=weights.intercept,
    )
    logger.info(
        f"Trained classifier for collection={collection.id} label={classifier_name}"
    )
    return ClassifierInfo(
        label=row["label"], collection_id=collection.id, trained_at=row["trained_at"]
    )


@router.get(
    "/collections/{collection_id}/classifiers",
    responses={
        200: {"description": "List of trained classifiers for the collection."},
        404: {"description": "Collection not found."},
    },
    tags=["Classifiers"],
    summary="List trained classifiers for a collection",
    operation_id="list_classifiers",
)
async def list_classifiers(
    collection: Collection = GetCollectionModel,
    store: AnnotationsStore = Depends(get_store),
) -> ClassifierListResponse:
    rows = store.list_classifiers(collection.id)
    return ClassifierListResponse(
        classifiers=[
            ClassifierInfo(
                label=r["label"],
                collection_id=collection.id,
                trained_at=r["trained_at"],
            )
            for r in rows
        ]
    )


@router.get(
    "/collections/{collection_id}/classifiers/{label}/export",
    responses={
        **error_responses(404, 422, 500),
        200: {
            "description": "Classifier weights as JSON file.",
            "model": ClassifierExportResponse,
            "headers": {
                "Content-Disposition": {
                    "description": "Attachment filename for the classifier JSON.",
                    "schema": {"type": "string"},
                }
            },
        },
    },
    tags=["Classifiers"],
    summary="Export classifier weights as JSON",
    operation_id="export_classifier",
)
async def export_classifier(
    collection: Collection = GetCollectionModel,
    label: str = None,
    store: AnnotationsStore = Depends(get_store),
) -> JSONResponse:
    row = store.load_classifier(collection.id, label)
    if not row:
        raise HTTPException(status_code=404, detail=f"Classifier '{label}' not found.")
    payload = {
        "label": row["label"],
        "collection_id": collection.id,
        "trained_at": row["trained_at"].isoformat(),
        "coef": row["coef"],
        "intercept": row["intercept"],
    }
    safe_label = label.replace(" ", "_")
    filename = f"classifier_{safe_label}.json"
    return JSONResponse(
        content=payload,
        headers={"Content-Disposition": attachment_content_disposition(filename)},
    )


@router.delete(
    "/collections/{collection_id}/classifiers/{label}",
    responses={
        200: {"description": "Classifier deleted."},
        404: {"description": "Collection or classifier not found."},
    },
    tags=["Classifiers"],
    summary="Delete a trained classifier",
    operation_id="delete_classifier",
)
async def delete_classifier(
    collection: Collection = GetCollectionModel,
    label: str = None,
    store: AnnotationsStore = Depends(get_store),
) -> ClassifierDeleteResponse:
    deleted = store.delete_classifier(collection.id, label)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Classifier '{label}' not found.")
    return ClassifierDeleteResponse(deleted=True)
