# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from threading import Lock
from typing import Annotated, Any, Dict, Literal, Optional, Union

from fastapi import APIRouter, Body, Depends, HTTPException, Query, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, model_validator

from src.visual_search.common.annotations_store import (
    AnnotationConflictError,
    AnnotationsStore,
)
from src.visual_search.common.apis.collections import GetCollectionModel, GetPipeline
from src.visual_search.common.db_models import get_collections
from src.visual_search.common.models import Collection, SearchRequest
from src.visual_search.common.openapi_contract import error_responses
from src.visual_search.common.pipelines import EnabledPipeline

router = APIRouter()


class Annotation(BaseModel):
    uid: str = Field(description="Unique annotation ID.")
    collection_id: str = Field(description="Collection ID that scoped this annotation.")
    project_id: str = Field(
        default="", description="Project ID this annotation belongs to."
    )
    document_id: str = Field(description="Retrieved document ID.")
    label: str = Field(description="User-provided text label.")
    label_type: str = Field(
        default="manual", description="Annotation type: 'manual' or 'autolabel'."
    )
    start_time: Optional[float] = Field(
        default=None, description="Start time in seconds."
    )
    end_time: Optional[float] = Field(default=None, description="End time in seconds.")


class AnnotationListResponse(BaseModel):
    annotations: list[Annotation]


class AnnotationLabelListResponse(BaseModel):
    labels: list[str]
    label_counts: dict[str, int] = Field(
        default_factory=dict, description="Number of distinct clips per label."
    )


class AnnotationCreateRequest(BaseModel):
    collection_id: str = Field(
        default="", description="Collection ID for search scoping."
    )
    project_id: str = Field(
        default="", description="Project ID this annotation belongs to."
    )
    document_id: str = Field(description="Retrieved document ID.")
    label: str = Field(description="User-provided text label.")
    label_type: Literal["manual", "autolabel"] = Field(
        default="manual", description="Annotation type: 'manual' or 'autolabel'."
    )
    start_time: Optional[float] = Field(
        default=None, description="Start time in seconds."
    )
    end_time: Optional[float] = Field(default=None, description="End time in seconds.")

    @model_validator(mode="after")
    def validate_times(self) -> "AnnotationCreateRequest":
        if self.start_time is not None and self.end_time is not None:
            if self.start_time >= self.end_time:
                raise ValueError("start_time must be less than end_time.")
        return self


class AnnotationResponse(BaseModel):
    annotation: Annotation


class AnnotationBatchCreateRequest(BaseModel):
    collection_id: str = Field(
        default="", description="Collection ID for search scoping."
    )
    project_id: str = Field(
        default="", description="Project ID this annotation belongs to."
    )
    document_ids: list[str] = Field(description="Retrieved document IDs.")
    label: str = Field(description="User-provided text label.")
    label_type: Literal["manual", "autolabel"] = Field(
        default="manual", description="Annotation type: 'manual' or 'autolabel'."
    )


class AnnotationBatchResponse(BaseModel):
    annotations: list[Annotation]


class AnnotationDeleteResponse(BaseModel):
    deleted: bool


class AnnotationUpdateTimesRequest(BaseModel):
    start_time: Optional[float] = Field(
        default=None,
        description="New start time in seconds. Omit to preserve; null clears it.",
    )
    end_time: Optional[float] = Field(
        default=None,
        description="New end time in seconds. Omit to preserve; null clears it.",
    )

    @model_validator(mode="after")
    def validate_times(self) -> "AnnotationUpdateTimesRequest":
        if self.start_time is not None and self.end_time is not None:
            if self.start_time >= self.end_time:
                raise ValueError("start_time must be less than end_time.")
        return self


class AnnotationLabelDeleteRequest(BaseModel):
    collection_id: str = Field(description="Collection ID scoping the label deletion.")
    label: str = Field(description="Label to delete from the collection.")


class AnnotationLabelDeleteResponse(BaseModel):
    deleted_count: int = Field(description="Number of annotations deleted.")


class AnnotationLabelMergeRequest(BaseModel):
    collection_id: str = Field(description="Collection ID scoping the merge.")
    source_label: str = Field(description="Label to merge from (will be removed).")
    target_label: str = Field(description="Label to merge into.")


class AnnotationLabelMergeResponse(BaseModel):
    merged_count: int = Field(
        description="Number of annotations moved to target label."
    )


class AnnotationUploadItem(BaseModel):
    document_id: str
    label: str
    collection_id: str = Field(default="")
    project_id: str = Field(default="")
    start_time: Optional[float] = Field(default=None)
    end_time: Optional[float] = Field(default=None)

    @model_validator(mode="after")
    def validate_times(self) -> "AnnotationUploadItem":
        if self.start_time is not None and self.end_time is not None:
            if self.start_time >= self.end_time:
                raise ValueError("start_time must be less than end_time.")
        return self


MAX_ANNOTATION_BATCH = 10000


class AnnotationUploadRequest(BaseModel):
    annotations: list[AnnotationUploadItem] = Field(
        ...,
        max_items=MAX_ANNOTATION_BATCH,
        description=(
            f"Up to {MAX_ANNOTATION_BATCH} annotations per request. "
            "Larger batches must be split client-side."
        ),
    )


class AnnotationUploadResponse(BaseModel):
    created_count: int
    skipped_count: int = Field(
        description="Number of duplicate annotations skipped. Invalid rows reject the entire request."
    )


class AnnotationLabelRenameRequest(BaseModel):
    collection_id: str = Field(description="Collection ID scoping the label rename.")
    old_label: str = Field(description="Existing label name to rename.")
    new_label: str = Field(description="New label name to replace it with.")


class AnnotationLabelRenameResponse(BaseModel):
    updated_count: int = Field(description="Number of annotations updated.")


_annotations_store_singleton: Optional[AnnotationsStore] = None
_annotations_store_lock = Lock()


def get_store() -> AnnotationsStore:
    """Return the module-level AnnotationsStore singleton.

    The store runs DDL (CREATE TABLE IF NOT EXISTS, indexes) in __init__.
    Caching avoids re-running DDL on every request and prevents Postgres
    connection exhaustion under load.
    """
    global _annotations_store_singleton
    if _annotations_store_singleton is None:
        with _annotations_store_lock:
            if _annotations_store_singleton is None:
                _annotations_store_singleton = AnnotationsStore()
    return _annotations_store_singleton


@router.get(
    "/annotations",
    tags=["Annotations"],
    summary="List annotations",
    response_model=AnnotationListResponse,
)
def list_annotations(
    document_ids: list[str] | None = Query(default=None),
    project_id: str | None = Query(default=None),
    limit: int = Query(default=1000, ge=1, le=10000),
    offset: int = Query(default=0, ge=0),
) -> AnnotationListResponse:
    """List annotations with pagination.

    Defaults to a 1000-row page to prevent unbounded full-table scans.
    Pass `limit` and `offset` to page through larger result sets.
    """
    store = get_store()
    rows = store.list_annotations(document_ids, project_id)
    return AnnotationListResponse(annotations=rows[offset : offset + limit])


@router.get(
    "/annotations/labels",
    tags=["Annotations"],
    summary="List labels for a collection",
    responses=error_responses(404, 422),
    response_model=AnnotationLabelListResponse,
)
def list_annotation_labels(
    collection_id: str = Query(...),
    project_id: str | None = Query(default=None),
) -> AnnotationLabelListResponse:
    # The collection registry belongs to the configured Milvus or LanceDB
    # backend; an empty annotation table does not establish its existence.
    get_collections(collection_id)
    store = get_store()
    label_counts = store.list_label_counts(collection_id, project_id)
    return AnnotationLabelListResponse(
        labels=list(label_counts.keys()), label_counts=label_counts
    )


@router.post(
    "/annotations",
    tags=["Annotations"],
    summary="Create an annotation",
    response_model=AnnotationResponse,
    status_code=status.HTTP_201_CREATED,
    responses=error_responses(400, 422),
)
def create_annotation(payload: AnnotationCreateRequest) -> AnnotationResponse:
    store = get_store()
    try:
        annotation = store.create_annotation(
            payload.document_id,
            payload.label,
            payload.collection_id,
            payload.project_id,
            payload.start_time,
            payload.end_time,
            payload.label_type,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return AnnotationResponse(annotation=annotation)


@router.post(
    "/annotations/batch",
    tags=["Annotations"],
    summary="Create annotations for multiple documents",
    description="Create annotations atomically. A blank document ID or label rejects the entire batch with HTTP 400.",
    response_model=AnnotationBatchResponse,
    status_code=status.HTTP_201_CREATED,
    responses=error_responses(400, 422),
)
def create_annotations_batch(
    payload: AnnotationBatchCreateRequest,
) -> AnnotationBatchResponse:
    store = get_store()
    try:
        annotations = store.create_annotations(
            payload.document_ids,
            payload.label,
            payload.collection_id,
            payload.project_id,
            payload.label_type,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return AnnotationBatchResponse(annotations=annotations)


@router.put(
    "/annotations/labels",
    tags=["Annotations"],
    summary="Rename a label across a collection",
    description=(
        "Renames all matching annotations atomically. An existing target annotation "
        "with the same project, document and time bounds rejects the whole request "
        "with 409. Distinct projects and time ranges remain separate."
    ),
    responses=error_responses(400, 404, 409, 422),
    response_model=AnnotationLabelRenameResponse,
)
def rename_annotation_label(
    payload: AnnotationLabelRenameRequest,
) -> AnnotationLabelRenameResponse:
    store = get_store()
    try:
        updated_count = store.rename_label(
            payload.collection_id,
            payload.old_label,
            payload.new_label,
        )
    except AnnotationConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if updated_count == 0:
        raise HTTPException(
            status_code=404,
            detail=f"Label '{payload.old_label}' not found in collection '{payload.collection_id}'.",
        )
    return AnnotationLabelRenameResponse(updated_count=updated_count)


@router.patch(
    "/annotations/{annotation_id}",
    tags=["Annotations"],
    summary="Update annotation timestamps",
    description="Preserves omitted boundaries and clears explicit null values. Returns 409 without changes when the resulting timestamps duplicate another annotation in the same collection, project, document and label.",
    responses=error_responses(404, 409, 422),
    response_model=AnnotationResponse,
)
def update_annotation_times(
    annotation_id: str, payload: AnnotationUpdateTimesRequest
) -> AnnotationResponse:
    store = get_store()
    try:
        annotation = store.update_annotation_times(
            annotation_id, **payload.model_dump(exclude_unset=True)
        )
    except AnnotationConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if annotation is None:
        raise HTTPException(status_code=404, detail="Annotation not found.")
    return AnnotationResponse(annotation=annotation)


@router.delete(
    "/annotations/labels",
    tags=["Annotations"],
    summary="Delete all annotations for a label in a collection",
    response_model=AnnotationLabelDeleteResponse,
    responses=error_responses(400, 404, 422),
)
def delete_annotation_label(
    collection_id: str = Query(...),
    label: str = Query(...),
) -> AnnotationLabelDeleteResponse:
    store = get_store()
    try:
        deleted_count = store.delete_label(collection_id, label)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if deleted_count == 0:
        raise HTTPException(
            status_code=404,
            detail=f"Label '{label}' not found in collection '{collection_id}'.",
        )
    return AnnotationLabelDeleteResponse(deleted_count=deleted_count)


@router.post(
    "/annotations/merge",
    tags=["Annotations"],
    summary="Merge one label into another across a collection",
    response_model=AnnotationLabelMergeResponse,
    responses=error_responses(400, 422),
)
def merge_annotation_labels(
    payload: AnnotationLabelMergeRequest,
) -> AnnotationLabelMergeResponse:
    store = get_store()
    try:
        merged_count = store.merge_labels(
            payload.collection_id, payload.source_label, payload.target_label
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return AnnotationLabelMergeResponse(merged_count=merged_count)


@router.post(
    "/annotations/upload",
    tags=["Annotations"],
    summary="Bulk upload annotations",
    description="Import annotations atomically. A blank document ID or label rejects the entire request with HTTP 400 and the invalid row index. Only duplicates count as skipped.",
    response_model=AnnotationUploadResponse,
    status_code=status.HTTP_201_CREATED,
    responses=error_responses(400, 422),
)
def upload_annotations(payload: AnnotationUploadRequest) -> AnnotationUploadResponse:
    store = get_store()
    try:
        result = store.upload_annotations([a.model_dump() for a in payload.annotations])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return AnnotationUploadResponse(**result)


@router.post(
    "/annotations/{annotation_id}/verify",
    tags=["Annotations"],
    summary="Verify an annotation (promote to manual)",
    description="Returns the manual annotation. Repeated verification succeeds without changing its identity or other fields.",
    responses=error_responses(404, 422),
    response_model=AnnotationResponse,
)
def verify_annotation(annotation_id: str) -> AnnotationResponse:
    store = get_store()
    annotation = store.verify_annotation(annotation_id)
    if annotation is None:
        raise HTTPException(status_code=404, detail="Annotation not found.")
    return AnnotationResponse(annotation=annotation)


@router.delete(
    "/annotations/{annotation_id}",
    tags=["Annotations"],
    summary="Delete an annotation",
    response_model=AnnotationDeleteResponse,
    responses=error_responses(404, 422),
)
def delete_annotation(annotation_id: str) -> AnnotationDeleteResponse:
    store = get_store()
    deleted = store.delete_annotation(annotation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Annotation not found.")
    return AnnotationDeleteResponse(deleted=True)


class AnnotateBatchBySearchRequest(BaseModel):
    project_id: str = Field(
        default="", description="Project ID this annotation belongs to."
    )
    label: str = Field(description="Label to apply to all matching documents.")
    label_type: Literal["manual", "autolabel"] = Field(
        default="autolabel", description="Annotation type: 'manual' or 'autolabel'."
    )
    search: SearchRequest = Field(
        description="Search parameters defining which documents to annotate."
    )


class AnnotateBatchBySearchResponse(BaseModel):
    annotated_count: int = Field(description="Number of annotations created.")


@router.post(
    "/collections/{collection_id}/annotations/batch-by-search",
    tags=["Annotations"],
    summary="Annotate all documents matching a search query",
    description=(
        "Runs the given search against the collection and applies a label to every returned document. "
        "Use `label_type='autolabel'` (default) when a classifier drives the search so results can be "
        "reviewed and promoted to manual later. Pass `label_type='manual'` to label results directly."
    ),
    response_model=AnnotateBatchBySearchResponse,
    status_code=status.HTTP_201_CREATED,
    responses=error_responses(400, 404, 422),
)
async def annotate_batch_by_search(
    collection: Annotated[Collection, GetCollectionModel],
    pipeline: Annotated[EnabledPipeline, GetPipeline],
    payload: AnnotateBatchBySearchRequest = Body(...),
) -> AnnotateBatchBySearchResponse:
    # Import here to avoid circular imports (search.py imports from annotations.py indirectly)
    from src.visual_search.v1.apis.search import search as run_search

    search_response = await run_search(collection, pipeline, payload.search)
    document_ids = [r.id for r in search_response.retrievals]
    if not document_ids:
        return AnnotateBatchBySearchResponse(annotated_count=0)

    store = await run_in_threadpool(get_store)
    try:
        annotations = await run_in_threadpool(
            store.create_annotations,
            document_ids,
            payload.label,
            collection.id,
            payload.project_id,
            payload.label_type,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return AnnotateBatchBySearchResponse(annotated_count=len(annotations))
