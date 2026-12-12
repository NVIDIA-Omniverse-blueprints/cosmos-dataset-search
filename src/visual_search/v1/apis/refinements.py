# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lifecycle API for durable asynchronous search refinements."""

from functools import lru_cache
from typing import Annotated, Any, Dict, List, Mapping, Optional, Union

import psycopg2
from fastapi import APIRouter, HTTPException, Path, Response
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.responses import PlainTextResponse

from ...common.models import ErrorResponse, RefinementSearchResponse, RetrievedDocument
from ...common.openapi_contract import (
    HTTPErrorResponse,
    RefinementErrorResponse,
    RequestValidationResponse,
    error_responses,
)
from ...common.refinement_contract import (
    DocumentRefinementDetail,
    RefinementAccepted,
    RefinementError,
    RefinementJobStatus,
    RefinementJobStatusResponse,
    RefinementLinks,
    RefinementMethod,
    RefinementQueueHealth,
    RefinementRequest,
    RefinementResultSummary,
    RefinementServiceHealth,
)
from ...common.refinement_jobs import (
    RefinementContextExpired,
    RefinementContextNotFound,
    RefinementJobNotFound,
    RefinementJobQueueFull,
    RefinementJobStore,
    RefinementJobStoreUnavailable,
    RefinementSchemaMigrationRequired,
)
from ...common.refinement_runtime import (
    RefinementRuntimeUnavailable,
    event_judge_route,
    get_refinement_runner_mode,
    initial_refinement_steps,
    refinement_algorithm_revision,
    refinement_job_retention_seconds,
    refinement_max_queued_jobs,
    refinement_max_queued_jobs_per_collection,
    refinement_poll_after_ms,
    refinement_queue_ttl_seconds,
    require_supported_runner_mode,
    resolve_refinement_models,
    validate_refinement_candidate_count,
)
from ...logger import logger
from ...refinement.event_reranker import EventRerankError, prepare_frozen_events

router = APIRouter(tags=["Search refinement"])

CollectionId = Annotated[
    str,
    Path(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_-]+$"),
]
RefinementId = Annotated[
    str,
    Path(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_-]+$"),
]
DocumentId = Annotated[str, Path(min_length=1, max_length=1024)]


@lru_cache(maxsize=1)
def get_refinement_job_store() -> RefinementJobStore:
    """Return one process-local store client backed by shared PostgreSQL."""

    return RefinementJobStore()


def _get_refinement_queue_stats():
    """Initialize storage and read queue state outside the event loop."""

    return get_refinement_job_store().get_queue_stats()


def refinement_links(collection_id: str, refinement_id: str) -> RefinementLinks:
    """Build stable relative links for one collection-scoped job."""

    base = f"/v1/collections/{collection_id}/refinements/{refinement_id}"
    return RefinementLinks(
        status=base,
        result=f"{base}/result",
        cancel=f"{base}/cancel",
    )


def _submission_error(
    *,
    status_code: int,
    code: str,
    message: str,
    retryable: bool = False,
) -> HTTPException:
    """Build one safe, stable submission error without provider internals."""

    detail = RefinementError(
        code=code,
        message=message,
        retryable=retryable,
    )
    return HTTPException(
        status_code=status_code,
        detail=detail.model_dump(mode="json", exclude_none=True),
    )


def _storage_unavailable_error(*, retryable: bool = True) -> HTTPException:
    return _submission_error(
        status_code=503,
        code="REFINEMENT_STORAGE_UNAVAILABLE",
        message="Refinement storage is temporarily unavailable.",
        retryable=retryable,
    )


def _queue_health(stats) -> RefinementQueueHealth:
    global_capacity = refinement_max_queued_jobs()
    return RefinementQueueHealth(
        queued=stats.queued,
        running=stats.running,
        cancel_requested=stats.cancel_requested,
        stale_leases=stats.stale_leases,
        oldest_queued_age_seconds=stats.oldest_queued_age_seconds,
        capacity_global=global_capacity,
        capacity_per_collection=refinement_max_queued_jobs_per_collection(),
        admission="saturated" if stats.queued >= global_capacity else "open",
    )


@router.get(
    "/refinements/health",
    response_model=RefinementServiceHealth,
    responses={
        503: {
            "description": "Refinement is unavailable or misconfigured.",
            "model": RefinementServiceHealth,
        }
    },
    summary="Check refinement readiness",
    operation_id="get_refinement_health",
)
async def get_refinement_health(response: Response) -> RefinementServiceHealth:
    """Report optional-runner configuration and durable queue readiness."""

    mode = get_refinement_runner_mode()
    if mode == "disabled":
        return RefinementServiceHealth(
            status="disabled",
            runner_mode=mode,
            storage="not_checked",
        )

    try:
        require_supported_runner_mode()
        stats = await run_in_threadpool(_get_refinement_queue_stats)
        queue = _queue_health(stats)
    except RefinementRuntimeUnavailable as exc:
        response.status_code = 503
        return RefinementServiceHealth(
            status="misconfigured",
            runner_mode=mode,
            storage="not_checked",
            error=RefinementError(
                code=exc.code,
                message=exc.message,
                retryable=exc.retryable,
            ),
        )
    except RefinementSchemaMigrationRequired:
        response.status_code = 503
        return RefinementServiceHealth(
            status="unavailable",
            runner_mode=mode,
            storage="unavailable",
            error=RefinementError(
                code="REFINEMENT_STORAGE_UNAVAILABLE",
                message="Refinement storage is temporarily unavailable.",
                retryable=False,
            ),
        )
    except RefinementJobStoreUnavailable:
        response.status_code = 503
        return RefinementServiceHealth(
            status="unavailable",
            runner_mode=mode,
            storage="unavailable",
            error=RefinementError(
                code="REFINEMENT_STORAGE_UNAVAILABLE",
                message="Refinement storage is temporarily unavailable.",
                retryable=True,
            ),
        )
    except psycopg2.Error:
        response.status_code = 503
        return RefinementServiceHealth(
            status="unavailable",
            runner_mode=mode,
            storage="unavailable",
            error=RefinementError(
                code="REFINEMENT_STORAGE_UNAVAILABLE",
                message="Refinement storage is temporarily unavailable.",
                retryable=True,
            ),
        )

    return RefinementServiceHealth(
        status="ready",
        runner_mode=mode,
        storage="ready",
        queue=queue,
    )


@router.get(
    "/refinements/metrics",
    response_class=PlainTextResponse,
    responses={
        503: {
            "description": "Refinement storage or runner is unavailable.",
            "content": {"text/plain": {"schema": {"type": "string"}}},
        }
    },
)
async def get_refinement_metrics() -> PlainTextResponse:
    """Expose low-cardinality Prometheus metrics backed by the shared queue."""

    mode = get_refinement_runner_mode()
    if mode == "disabled":
        return PlainTextResponse(
            "# TYPE cds_refinement_enabled gauge\n"
            "cds_refinement_enabled 0\n"
            "# TYPE cds_refinement_storage_up gauge\n"
            "cds_refinement_storage_up 1\n"
        )

    try:
        require_supported_runner_mode()
        stats = await run_in_threadpool(_get_refinement_queue_stats)
        queue = _queue_health(stats)
    except (
        RefinementRuntimeUnavailable,
        RefinementJobStoreUnavailable,
        RefinementSchemaMigrationRequired,
        psycopg2.Error,
    ):
        return PlainTextResponse(
            "# TYPE cds_refinement_enabled gauge\n"
            "cds_refinement_enabled 1\n"
            "# TYPE cds_refinement_storage_up gauge\n"
            "cds_refinement_storage_up 0\n",
            status_code=503,
        )

    oldest_age = queue.oldest_queued_age_seconds or 0.0
    body = "\n".join(
        [
            "# TYPE cds_refinement_enabled gauge",
            "cds_refinement_enabled 1",
            "# TYPE cds_refinement_storage_up gauge",
            "cds_refinement_storage_up 1",
            "# TYPE cds_refinement_jobs gauge",
            f'cds_refinement_jobs{{status="queued"}} {queue.queued}',
            f'cds_refinement_jobs{{status="running"}} {queue.running}',
            (
                'cds_refinement_jobs{status="cancel_requested"} '
                f"{queue.cancel_requested}"
            ),
            "# TYPE cds_refinement_stale_leases gauge",
            f"cds_refinement_stale_leases {queue.stale_leases}",
            "# TYPE cds_refinement_oldest_queued_age_seconds gauge",
            f"cds_refinement_oldest_queued_age_seconds {oldest_age}",
            "# TYPE cds_refinement_queue_capacity gauge",
            (
                'cds_refinement_queue_capacity{scope="global"} '
                f"{queue.capacity_global}"
            ),
            (
                'cds_refinement_queue_capacity{scope="collection"} '
                f"{queue.capacity_per_collection}"
            ),
        ]
    )
    return PlainTextResponse(body + "\n")


@router.post(
    "/collections/{collection_id}/refinements",
    response_model=RefinementAccepted,
    status_code=202,
    responses={
        **error_responses(500),
        422: {
            "description": "Invalid request, event context, or refinement model selection.",
            "model": Union[
                RefinementErrorResponse,
                RequestValidationResponse,
                HTTPErrorResponse,
                ErrorResponse,
            ],
        },
        404: {
            "description": "Refinement context not found.",
            "model": RefinementErrorResponse,
        },
        410: {
            "description": "Refinement context has expired.",
            "model": RefinementErrorResponse,
        },
        429: {
            "description": "Refinement queue is full.",
            "model": RefinementErrorResponse,
        },
        503: {
            "description": "Refinement service is unavailable.",
            "model": RefinementErrorResponse,
        },
    },
    summary="Start a refinement",
    operation_id="submit_refinement",
)
async def submit_refinement(
    collection_id: CollectionId,
    refinement_request: RefinementRequest,
) -> RefinementAccepted:
    """Queue one intent-specific job against an existing fast-result context."""

    owner_subject = None

    def _create_job():
        store = get_refinement_job_store()

        # This database-scoped preflight supplies the immutable candidate count
        # needed to build progress. The atomic create below repeats scope and
        # expiry validation in case the context changes between transactions.
        context = store.get_context_for_submission(
            refinement_request.context_id,
            collection_id,
            owner_subject,
        )

        validate_refinement_candidate_count(context.input_count)
        options = refinement_request.refinement_options()
        if options.method == RefinementMethod.EVENT_RERANK:
            prepare_frozen_events(context.payload["candidates"], options.max_events)
        models = resolve_refinement_models(options)
        payload = getattr(context, "payload", {})
        camera_aware = any(
            candidate.get("camera_context")
            for candidate in payload.get("candidates", [])
        )
        algorithm_revision = (
            refinement_algorithm_revision(options.method, camera_aware=True)
            if camera_aware
            else refinement_algorithm_revision(options.method)
        )
        steps = initial_refinement_steps(context.input_count, options.method)
        frozen_options = options.model_dump(mode="json")
        if options.method == RefinementMethod.EVENT_RERANK:
            frozen_options["_event_judge_route"] = event_judge_route()

        return store.create_job_from_context(
            context_id=context.id,
            collection_id=collection_id,
            owner_subject=owner_subject,
            intent=refinement_request.intent,
            options=frozen_options,
            models={
                role: model.model_dump(mode="json") for role, model in models.items()
            },
            algorithm_revision=algorithm_revision,
            steps=[step.model_dump(mode="json") for step in steps],
            poll_after_ms=refinement_poll_after_ms(),
            retention_seconds=refinement_job_retention_seconds(),
            queue_ttl_seconds=refinement_queue_ttl_seconds(),
            max_queued_jobs=refinement_max_queued_jobs(),
            max_queued_jobs_per_collection=(
                refinement_max_queued_jobs_per_collection()
            ),
        )

    try:
        record = await run_in_threadpool(_create_job)
    except EventRerankError as exc:
        raise _submission_error(
            status_code=422,
            code="REFINEMENT_EVENT_CONTEXT_INVALID",
            message=str(exc),
        ) from None
    except RefinementContextNotFound:
        raise _submission_error(
            status_code=404,
            code="REFINEMENT_CONTEXT_NOT_FOUND",
            message="Refinement context not found.",
        ) from None
    except RefinementContextExpired:
        raise _submission_error(
            status_code=410,
            code="REFINEMENT_CONTEXT_EXPIRED",
            message="Refinement context has expired.",
        ) from None
    except RefinementJobQueueFull:
        raise _submission_error(
            status_code=429,
            code="REFINEMENT_QUEUE_FULL",
            message="The refinement queue is full. Retry later.",
            retryable=True,
        ) from None
    except RefinementRuntimeUnavailable as exc:
        client_error_codes = {
            "REFINEMENT_MODEL_NOT_REGISTERED",
            "REFINEMENT_TOO_MANY_CANDIDATES",
        }
        raise _submission_error(
            status_code=422 if exc.code in client_error_codes else 503,
            code=exc.code,
            message=exc.message,
            retryable=exc.retryable,
        ) from None
    except ValidationError:
        logger.error(
            "Refinement submission rejected invalid server-side model configuration."
        )
        raise _submission_error(
            status_code=503,
            code="REFINEMENT_CONFIGURATION_INVALID",
            message="Refinement model configuration is invalid.",
        ) from None
    except RefinementJobStoreUnavailable:
        raise _storage_unavailable_error() from None
    except RefinementSchemaMigrationRequired:
        raise _storage_unavailable_error(retryable=False) from None
    except psycopg2.Error as exc:
        retryable = isinstance(
            exc,
            (psycopg2.OperationalError, psycopg2.InterfaceError),
        )
        logger.error(
            "PostgreSQL failed while submitting a refinement job (%s).",
            type(exc).__name__,
        )
        raise _submission_error(
            status_code=503,
            code="REFINEMENT_STORAGE_UNAVAILABLE",
            message="Refinement storage is temporarily unavailable.",
            retryable=retryable,
        ) from None

    return record.to_accepted(refinement_links(collection_id, record.id))


def _get_collection_job(
    store: RefinementJobStore,
    collection_id: str,
    refinement_id: str,
):
    try:
        record = store.get_job(refinement_id)
    except RefinementJobNotFound:
        raise _submission_error(
            status_code=404,
            code="REFINEMENT_JOB_NOT_FOUND",
            message="Refinement job not found.",
        ) from None
    except RefinementJobStoreUnavailable:
        raise _storage_unavailable_error() from None
    except RefinementSchemaMigrationRequired:
        raise _storage_unavailable_error(retryable=False) from None
    except psycopg2.Error:
        raise _storage_unavailable_error() from None
    if record.collection_id != collection_id:
        raise _submission_error(
            status_code=404,
            code="REFINEMENT_JOB_NOT_FOUND",
            message="Refinement job not found.",
        )
    return record


@router.get(
    "/collections/{collection_id}/refinements/{refinement_id}",
    response_model=RefinementJobStatusResponse,
    responses={404: {"description": "Refinement job not found."}},
    summary="Get refinement progress",
    operation_id="get_refinement_status",
)
def get_refinement_status(
    collection_id: CollectionId,
    refinement_id: RefinementId,
) -> RefinementJobStatusResponse:
    """Return a durable progress snapshot suitable for polling."""

    store = get_refinement_job_store()
    record = _get_collection_job(store, collection_id, refinement_id)
    return record.to_status_response(refinement_links(collection_id, refinement_id))


@router.post(
    "/collections/{collection_id}/refinements/{refinement_id}/cancel",
    response_model=RefinementJobStatusResponse,
    responses={404: {"description": "Refinement job not found."}},
    summary="Stop a refinement",
    operation_id="cancel_refinement",
)
def cancel_refinement(
    collection_id: CollectionId,
    refinement_id: RefinementId,
) -> RefinementJobStatusResponse:
    """Request cooperative cancellation; repeated requests are safe."""

    store = get_refinement_job_store()
    _get_collection_job(store, collection_id, refinement_id)
    try:
        record = store.request_cancel(refinement_id)
    except RefinementJobNotFound:
        # A terminal record may reach its retention deadline between the scope
        # check and cancellation request.
        raise _submission_error(
            status_code=404,
            code="REFINEMENT_JOB_NOT_FOUND",
            message="Refinement job not found.",
        ) from None
    except RefinementJobStoreUnavailable:
        raise _storage_unavailable_error() from None
    except RefinementSchemaMigrationRequired:
        raise _storage_unavailable_error(retryable=False) from None
    except psycopg2.Error:
        raise _storage_unavailable_error() from None
    return record.to_status_response(refinement_links(collection_id, refinement_id))


@router.get(
    "/collections/{collection_id}/refinements/{refinement_id}/result",
    response_model=RefinementSearchResponse,
    responses={
        **error_responses(409, 422, 500),
        404: {
            "description": "Refinement job not found.",
            "model": RefinementErrorResponse,
        },
        503: {
            "description": "Refinement storage is unavailable.",
            "model": RefinementErrorResponse,
        },
    },
    summary="Get a completed refined ranking",
    operation_id="get_refinement_result",
)
async def get_refinement_result(
    collection_id: CollectionId,
    refinement_id: RefinementId,
) -> RefinementSearchResponse:
    """Return the frozen fast candidates in final refinement order."""

    def _read_result():
        store = get_refinement_job_store()
        try:
            bundle = store.get_result_bundle(refinement_id)
        except RefinementJobNotFound:
            raise _submission_error(
                status_code=404,
                code="REFINEMENT_JOB_NOT_FOUND",
                message="Refinement job not found.",
            ) from None
        if bundle.record.collection_id != collection_id:
            raise _submission_error(
                status_code=404,
                code="REFINEMENT_JOB_NOT_FOUND",
                message="Refinement job not found.",
            )
        return bundle

    try:
        bundle = await run_in_threadpool(_read_result)
    except (RefinementJobStoreUnavailable, psycopg2.Error):
        raise _storage_unavailable_error() from None
    except RefinementSchemaMigrationRequired:
        raise _storage_unavailable_error(retryable=False) from None
    record = bundle.record
    result_data = bundle.result
    context_payload = bundle.context_payload
    if record.status not in {
        RefinementJobStatus.SUCCEEDED,
        RefinementJobStatus.SUCCEEDED_WITH_WARNINGS,
    }:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "REFINEMENT_NOT_COMPLETE",
                "status": record.status.value,
            },
        )

    if result_data is None or context_payload is None:
        logger.error(
            "Completed refinement %s is missing durable output.", refinement_id
        )
        raise HTTPException(
            status_code=500,
            detail="Completed refinement output is unavailable.",
        )

    result = RefinementResultSummary.model_validate(result_data)
    candidates = {
        candidate["document_id"]: candidate
        for candidate in context_payload.get("candidates", [])
    }
    retrievals: List[RetrievedDocument] = []
    credentials_cache: Dict[str, Optional[Dict[str, str]]] = {}
    for ranking_item in sorted(result.ranking, key=lambda item: item.output_rank):
        candidate = candidates.get(ranking_item.document_id)
        if candidate is None:
            raise _submission_error(
                status_code=500,
                code="REFINEMENT_OUTPUT_INCONSISTENT",
                message="Refinement output is inconsistent.",
            )
        retrievals.append(
            await _restore_candidate_asset_url(candidate, credentials_cache)
        )

    return RefinementSearchResponse(retrievals=retrievals, refinement=result)


async def _restore_candidate_asset_url(
    candidate: Mapping[str, Any],
    credentials_cache: Dict[str, Optional[Dict[str, str]]],
) -> RetrievedDocument:
    """Regenerate an asset URL from private canonical context metadata."""

    retrieval_data = dict(candidate["retrieval"])
    if candidate.get("camera_views"):
        public_views = {
            view["id"]: dict(view) for view in retrieval_data.get("camera_views", [])
        }
        restored_views = []
        for source in candidate["camera_views"]:
            restored = await _restore_candidate_asset_url(source, credentials_cache)
            view = public_views[source["document_id"]]
            view.update(
                asset_url=restored.asset_url,
                dataset_id=restored.dataset_id,
                metadata=restored.metadata,
            )
            restored_views.append(view)
        retrieval_data["camera_views"] = restored_views
    media = candidate.get("media") or {}
    if not media.get("generate_asset_url", True):
        return RetrievedDocument.model_validate(retrieval_data)

    uri = media.get("uri")
    if not isinstance(uri, str) or not uri:
        return RetrievedDocument.model_validate(retrieval_data)

    asset_url: Optional[str] = None
    try:
        if uri.startswith("s3://"):
            from .search import get_custom_aws_credentials, get_presigned_url

            storage_secrets = media.get("storage_secrets")
            credentials = None
            if storage_secrets:
                if storage_secrets not in credentials_cache:
                    credentials_cache[storage_secrets] = (
                        await get_custom_aws_credentials(storage_secrets)
                    )
                credentials = credentials_cache[storage_secrets]
            asset_url = (await get_presigned_url(uri, credentials)).presigned_url
        elif uri.startswith(("http://", "https://")):
            asset_url = uri
    except Exception:
        logger.warning(
            "Could not regenerate asset URL for refinement candidate %s.",
            candidate.get("document_id"),
        )

    retrieval_data["asset_url"] = asset_url
    metadata = dict(retrieval_data.get("metadata") or {})
    if asset_url and "source_url" in metadata:
        metadata["source_url"] = asset_url
        retrieval_data["metadata"] = metadata
    return RetrievedDocument.model_validate(retrieval_data)


@router.get(
    "/collections/{collection_id}/refinements/{refinement_id}/documents/{document_id}",
    response_model=DocumentRefinementDetail,
    responses={
        404: {"description": "Refinement job or document detail not found."},
    },
    summary="Get refinement evidence for one document",
    operation_id="get_refinement_document_detail",
)
def get_refinement_document_detail(
    collection_id: CollectionId,
    refinement_id: RefinementId,
    document_id: DocumentId,
) -> DocumentRefinementDetail:
    """Return lazily fetched candidate evidence without exposing storage metadata."""

    store = get_refinement_job_store()
    _get_collection_job(store, collection_id, refinement_id)
    try:
        detail = store.get_detail(refinement_id, document_id)
    except RefinementJobStoreUnavailable:
        raise _storage_unavailable_error() from None
    except RefinementSchemaMigrationRequired:
        raise _storage_unavailable_error(retryable=False) from None
    except psycopg2.Error:
        raise _storage_unavailable_error() from None
    if detail is None:
        raise _submission_error(
            status_code=404,
            code="REFINEMENT_DOCUMENT_NOT_FOUND",
            message="Refinement document detail not found.",
        )
    return DocumentRefinementDetail.model_validate(detail)
