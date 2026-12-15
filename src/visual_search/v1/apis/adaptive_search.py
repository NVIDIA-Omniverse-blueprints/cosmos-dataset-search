# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Submit adaptive jobs and retrieve their progress and final results."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore
from typing import Any, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from src.haystack.components.vector_store import selected_backend

from ...hybrid.multi_embedding import MultiEmbeddingRetriever
from ...hybrid.request_store import JobStore, QueueFull, RequestConflict
from ...hybrid.service import AdaptiveSearchRequest

router = APIRouter()

# Keep slow native registry I/O away from the shared request worker pool. Lance
# filesystem calls cannot be cancelled, so timed-out calls retain their slot
# until the underlying read really finishes. No unbounded executor queue forms.
_COLLECTION_LOOKUP_TIMEOUT_SECONDS = 5
_COLLECTION_LOOKUP_WORKERS = 4
_COLLECTION_LOOKUP_EXECUTOR = ThreadPoolExecutor(
    max_workers=_COLLECTION_LOOKUP_WORKERS, thread_name_prefix="adaptive-registry"
)
_COLLECTION_LOOKUP_SLOTS = BoundedSemaphore(_COLLECTION_LOOKUP_WORKERS)


def _registry_unavailable():
    return HTTPException(
        status_code=503,
        detail="Collection registry is unavailable; retry with the same key.",
    )


def _start_collection_lookup(collection_id):
    from ...common.db_models import get_collections

    slots = _COLLECTION_LOOKUP_SLOTS
    if not slots.acquire(blocking=False):
        raise _registry_unavailable()
    try:
        # PyMilvus only applies its retry budget to integer timeout values.
        future = _COLLECTION_LOOKUP_EXECUTOR.submit(
            get_collections, collection_id, timeout=5
        )
    except BaseException:
        slots.release()
        raise
    future.add_done_callback(lambda _: slots.release())
    return future


def _validate_collection(collection_id):
    future = _start_collection_lookup(collection_id)
    try:
        return future.result(timeout=_COLLECTION_LOOKUP_TIMEOUT_SECONDS)
    except HTTPException:
        raise
    except Exception:
        future.cancel()
        raise _registry_unavailable() from None


class AdaptiveJobResponse(BaseModel):
    """Public job state returned by submission and polling."""

    job_id: str
    status: Literal["queued", "running", "completed", "failed", "interrupted"]
    stage: str
    progress: dict[str, int] = Field(description="Completed-work counters by name.")
    created_at: float = Field(description="Creation time as Unix epoch seconds.")
    started_at: float | None
    finished_at: float | None
    heartbeat_at: float | None
    elapsed_seconds: float
    error: str | None
    error_details: dict[str, Any] | None
    payload_expired: bool
    status_url: str = Field(description="Collection-scoped job polling path.")
    result_url: str = Field(description="Collection-scoped result retrieval path.")


class AdaptiveSearchResult(BaseModel):
    """Completed ranking with its scoring, retrieval and generation trace."""

    adaptive_ranking: list[str] = Field(description="Document IDs in final rank order.")
    baseline: dict[str, Any]
    best: dict[str, Any]
    trials: list[dict[str, Any]]
    skipped: list[dict[str, Any]]
    stop_reason: str
    unique_reranked: int
    unique_judged: int
    final_judging: dict[str, int]
    judge_tie_break_cutoff: int
    ranking_policy: str
    retrieval_ranks: dict[str, dict[str, int]]
    final_scores: dict[str, dict[str, float]]
    protocol: dict[str, int | float]
    scoring_profile: Literal["report", "production"]
    generation: dict[str, Any]
    multi_embedding: dict[str, Any] | None
    retrieval_receipts: dict[str, dict[str, Any] | None]


class AdaptiveErrorResponse(BaseModel):
    """Request or service error outside a persisted job result."""

    detail: str


_POLL_HEADERS = {
    "Location": {
        "description": "Collection-scoped job polling path.",
        "schema": {"type": "string"},
    },
    "Retry-After": {
        "description": "Suggested polling interval in seconds.",
        "schema": {"type": "string", "example": "5"},
    },
}


async def get_collection(collection_id: str):
    """Resolve an existing collection independently of the HTTP request lifetime."""
    future = _start_collection_lookup(collection_id)
    try:
        return await asyncio.wait_for(
            asyncio.wrap_future(future), timeout=_COLLECTION_LOOKUP_TIMEOUT_SECONDS
        )
    except HTTPException:
        raise
    except Exception:
        future.cancel()
        raise _registry_unavailable() from None


def get_pipeline(collection=Depends(get_collection)):
    """Return the configured retrieval pipeline for this collection."""
    from ...common.apis.collections import pipeline_handler

    return pipeline_handler(collection)


async def retrieve_candidates(
    collection, pipeline, query, depth, *, caption_semantic=False
):
    """Retrieve canonical media candidates without generating signed asset URLs."""
    from ...common.models import SearchRequest
    from .search import _execute_fast_search

    def retrieve():
        """Run blocking retrieval and candidate capture outside the worker loop."""
        # The unsigned candidate path performs synchronous pipeline/storage work;
        # run its async entry point on a private loop in the background thread.
        return asyncio.run(
            _execute_fast_search(
                collection,
                pipeline,
                SearchRequest(
                    query=None if caption_semantic else query,
                    caption_semantic_query=query["text"] if caption_semantic else None,
                    top_k=depth,
                    search_params={
                        # LanceDB selects its own index defaults: FLAT has no
                        # probes and IVF_FLAT searches all partitions by default.
                        **({"nprobe": 128} if selected_backend() == "milvus" else {}),
                        **(
                            {"group_by_field": "parent_clip_id"}
                            if "video" in query
                            and "cosmos_pyramidal"
                            in (getattr(collection, "pipeline", None) or "")
                            else {}
                        ),
                    },
                    generate_asset_url=False,
                ),
                refinement_candidate_limit=depth,
            )
        )

    task = asyncio.create_task(asyncio.to_thread(retrieve))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        # Cancellation cannot stop a running synchronous call. Keep the worker
        # slot occupied until it drains, even if cancellation is requested again.
        # The independent watchdog exposes deadline expiry while we wait.
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not task.cancelled():
            task.exception()  # Consume any late failure; cancellation takes precedence.
        raise


async def create_multi_retriever(options, collection):
    from ...config import settings

    if getattr(settings, "caption_embed_provider", None) != "nemotron3":
        raise ValueError(
            "Multi-embedding requires Nemotron caption provider support, "
            "CAPTION_EMBED_PROVIDER=nemotron3, and a matching caption index"
        )
    video_collection = await get_collection(options.video_collection_id)
    pipelines = {str(c.id): get_pipeline(c) for c in (collection, video_collection)}

    async def search(target, query, depth, *, caption_semantic):
        return await retrieve_candidates(
            target,
            pipelines[str(target.id)],
            query,
            depth,
            caption_semantic=caption_semantic,
        )

    return MultiEmbeddingRetriever(options, collection, video_collection, search)


def job_response(http_request, collection_id, job, status_code=200):
    """Build customer polling links that preserve the mounted proxy prefix."""
    root = http_request.url_for(
        "adaptive_status", collection_id=collection_id, job_id=job["job_id"]
    ).path
    return JSONResponse(
        {**job, "status_url": root, "result_url": root + "/result"},
        status_code=status_code,
        headers={"Location": root, "Retry-After": "5"},
    )


@router.post(
    "/collections/{collection_id}/adaptive-search",
    tags=["Retrieval"],
    status_code=202,
    response_model=None,
    responses={
        202: {
            "model": AdaptiveJobResponse,
            "description": "Job accepted, or existing job returned for the same key.",
            "headers": _POLL_HEADERS,
        },
        404: {
            "model": AdaptiveErrorResponse,
            "description": "Primary or multi-embedding video collection not found.",
        },
        409: {
            "model": AdaptiveErrorResponse,
            "description": "Idempotency key conflicts with a previous operation.",
        },
        429: {
            "model": AdaptiveErrorResponse,
            "description": "Adaptive job queue is full.",
            "headers": {"Retry-After": _POLL_HEADERS["Retry-After"]},
        },
        503: {
            "model": AdaptiveErrorResponse,
            "description": "Adaptive job storage or collection registry is unavailable.",
        },
    },
)
async def adaptive_search(
    collection_id: str,
    request: AdaptiveSearchRequest,
    http_request: Request,
    idempotency_key: str = Header(
        ..., min_length=16, max_length=128, pattern=r"^[A-Za-z0-9_.:-]+$"
    ),
    collection=Depends(get_collection),
):
    """Persist one job and return immediately; repeated keys return the same job."""

    def validate_new():
        if request.multi_embedding is not None:
            _validate_collection(request.multi_embedding.video_collection_id)

    try:
        store = JobStore.from_env()
        job = await run_in_threadpool(
            store.submit,
            collection_id,
            idempotency_key,
            request.model_dump(mode="json"),
            validate_new=validate_new,
        )
    except HTTPException:
        raise
    except RequestConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from None
    except QueueFull as error:
        raise HTTPException(
            status_code=429, detail=str(error), headers={"Retry-After": "5"}
        ) from None
    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Adaptive job storage is unavailable; retry with the same key.",
        ) from None
    return job_response(http_request, collection_id, job, 202)


async def read_job(collection_id, job_id, *, result=False):
    """Read collection-scoped state and sanitize storage failures for the API."""
    try:
        job = await run_in_threadpool(
            JobStore.from_env().get, collection_id, job_id, result=result
        )
    except Exception:
        raise HTTPException(
            status_code=503, detail="Adaptive job storage is unavailable."
        ) from None
    if job is None:
        raise HTTPException(status_code=404, detail="Adaptive job not found.")
    return job


@router.get(
    "/collections/{collection_id}/adaptive-search/jobs/{job_id}",
    tags=["Retrieval"],
    response_model=None,
    responses={
        200: {"model": AdaptiveJobResponse, "headers": _POLL_HEADERS},
        404: {
            "model": AdaptiveErrorResponse,
            "description": "Collection or adaptive job not found.",
        },
        503: {
            "model": AdaptiveErrorResponse,
            "description": "Adaptive job storage is unavailable.",
        },
    },
)
async def adaptive_status(
    collection_id: str,
    job_id: str,
    http_request: Request,
    collection=Depends(get_collection),
):
    """Read stage, completed-work counters, timestamps and worker heartbeat."""
    return job_response(
        http_request, collection_id, await read_job(collection_id, job_id)
    )


@router.get(
    "/collections/{collection_id}/adaptive-search/jobs/{job_id}/result",
    tags=["Retrieval"],
    # Models document the stored payloads without filtering or changing them.
    response_model=None,
    responses={
        200: {"model": AdaptiveSearchResult, "description": "Completed ranking."},
        202: {
            "model": AdaptiveJobResponse,
            "description": "Job is queued or running; poll again later.",
            "headers": _POLL_HEADERS,
        },
        404: {
            "model": AdaptiveErrorResponse,
            "description": "Collection or adaptive job not found.",
        },
        409: {
            "model": AdaptiveJobResponse,
            "description": "Job failed or was interrupted; no ranking is available.",
            "headers": _POLL_HEADERS,
        },
        410: {
            "model": AdaptiveJobResponse,
            "description": "Completed result payload expired; the job is not rerun.",
            "headers": _POLL_HEADERS,
        },
        503: {
            "model": AdaptiveErrorResponse,
            "description": "Adaptive job storage is unavailable.",
        },
    },
)
async def adaptive_result(
    collection_id: str,
    job_id: str,
    http_request: Request,
    collection=Depends(get_collection),
):
    """Return the final ranking or the current non-success job state."""
    job = await read_job(collection_id, job_id, result=True)
    if job["status"] == "completed":
        if job["payload_expired"]:
            job["error"] = "Result payload expired; this operation will not run again."
            job["error_details"] = {"code": "RESULT_EXPIRED"}
            return job_response(http_request, collection_id, job, 410)
        return job["result"]
    code = 409 if job["status"] in {"failed", "interrupted"} else 202
    return job_response(http_request, collection_id, job, code)
