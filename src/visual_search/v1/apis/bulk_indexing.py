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

# ============================================================================ #
#  src/visual_search/v1/apis/bulk_indexing.py                                  #
#  – FastAPI endpoints for Milvus bulk-insert + job monitoring                 #
# ============================================================================ #

from __future__ import annotations

import asyncio
from typing import Any
from uuid import UUID

import fsspec
import psycopg2
from botocore.exceptions import BotoCoreError, ClientError
from fastapi import APIRouter, BackgroundTasks, HTTPException
from pymilvus import BulkInsertState, MilvusException
from starlette.concurrency import run_in_threadpool

from src.haystack.components.vector_store import (
    is_lance_document_store,
    is_vector_document_store,
)
from src.visual_search.common.cradio_v4 import reject_external_vectors
from src.visual_search.common.db_models import get_collections
from src.visual_search.common.metadata_update_jobs import (
    MetadataJobConflict,
    MetadataJobNotFound,
    MetadataUpdateJobs,
)
from src.visual_search.common.metadata_updates import (
    MAX_UPLOAD_BYTES,
    MetadataValidationError,
)
from src.visual_search.common.milvus_import import (
    ImportStagingError,
    MilvusImportStaging,
)
from src.visual_search.common.models import (
    InsertDataRequest,
    InsertDataResponse,
    JobDetail,
    JobStatusResponse,
    MetadataJobResponse,
)
from src.visual_search.common.multicamera import (
    MULTICAMERA_PIPELINE,
    get_multicamera_config,
)
from src.visual_search.common.openapi_contract import error_responses
from src.visual_search.common.pipelines import (
    EnabledPipeline,
    enabled_pipelines,
    get_document_stores,
    get_pipeline_by_collection,
)
from src.visual_search.common.pyramidal import PREEMBEDDED_ERROR, PYRAMIDAL_PIPELINE
from src.visual_search.common.remote_fetch import (
    FetchPolicyError,
    validate_s3_endpoint,
    validate_s3_paths,
)
from src.visual_search.common.s3_import import guarded_s3_storage_options
from src.visual_search.exceptions import InputValidationError
from src.visual_search.logger import logger
from src.visual_search.v1.apis.utils.milvus_utils import (
    MilvusServiceError,
    build_storage_options,
    create_safe_name,
    validate_multicamera_parquet,
    validate_parquet_schema,
)

router = APIRouter()

# --------------------------------------------------------------------------- #
#  Helpers                                                                    #
# --------------------------------------------------------------------------- #


def _resolve_pipeline(collection_id: str) -> EnabledPipeline:
    stored = get_collections(collection_id)
    if not stored:
        raise HTTPException(404, f"Collection {collection_id} does not exist")
    pipeline_key = stored.pipeline

    try:
        return enabled_pipelines[pipeline_key]
    except KeyError:
        raise HTTPException(
            400,
            f"Disabled/Unknown pipeline {pipeline_key}\n"
            f"Enabled pipelines: {list(enabled_pipelines)}",
        )


def _safe_is_milvus(ds: Any) -> bool:
    """
    `isinstance(ds, MilvusDocumentStore)` but tolerant of the
    test-suite patch that turns `MilvusDocumentStore` into a MagicMock.
    """
    if is_vector_document_store(ds):
        return True

    # Duck-type check for test doubles
    return all(
        hasattr(ds, attr)
        for attr in (
            "bulk_insert_files",
            "get_bulk_insert_state",
            "list_bulk_insert_tasks",
        )
    )


def _get_milvus_store(pipeline: EnabledPipeline):
    for ds in get_document_stores(pipeline.index_pipeline):
        if _safe_is_milvus(ds):
            return ds
    stores = get_document_stores(pipeline.index_pipeline)
    return stores[0] if stores else None


def get_metadata_jobs():
    return MetadataUpdateJobs()


def get_metadata_target(collection_id):
    _resolve_pipeline(collection_id)  # Preserve collection/pipeline validation.
    collection = get_collections(collection_id)
    store = _get_milvus_store(get_pipeline_by_collection(collection))
    if store is None or not _safe_is_milvus(store):
        raise HTTPException(
            400, "Metadata updates require a Milvus or LanceDB collection."
        )
    return collection, store


def _metadata_collection_generation(collection_id, store):
    if is_lance_document_store(store):
        return store._table_generation(create_safe_name(collection_id))
    return None


def read_metadata_artifact(path, storage_options):
    """Read a bounded immutable snapshot, using the existing S3 credentials contract."""
    try:
        options = guarded_s3_storage_options(storage_options)
        with fsspec.open(path, "rb", **options) as source:
            data = source.read(MAX_UPLOAD_BYTES + 1)
    except FetchPolicyError as exc:
        raise HTTPException(400, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, "Metadata Parquet file not found.") from exc
    except PermissionError as exc:
        raise HTTPException(403, "Access to metadata Parquet was denied.") from exc
    except (OSError, BotoCoreError, ClientError) as exc:
        raise HTTPException(
            502, "Unable to read metadata Parquet from storage."
        ) from exc
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Metadata Parquet exceeds 64 MiB.")
    return data


def run_metadata_job(jobs, collection_id, job_id, store):
    try:
        jobs.run(
            collection_id,
            job_id,
            client=store.client,
            collection_name=create_safe_name(collection_id),
            backend="lancedb" if is_lance_document_store(store) else "milvus",
        )
    except Exception as exc:  # noqa: BLE001 - isolate background failures
        logger.error("Metadata job %s interrupted (%s)", job_id, type(exc).__name__)


def submit_metadata_update(request, background_tasks):
    collection, store = get_metadata_target(request.collection_name)
    collection_generation = _metadata_collection_generation(collection.id, store)
    options = build_storage_options(
        request.access_key, request.secret_key, request.endpoint_url
    )
    data = read_metadata_artifact(request.parquet_paths[0], options)
    jobs = get_metadata_jobs()
    try:
        job = jobs.create(
            collection.id,
            data,
            request.batch_size,
            request.dry_run,
            collection_generation=collection_generation,
        )
    except MetadataValidationError as exc:
        raise HTTPException(422, str(exc)) from exc
    except psycopg2.Error as exc:
        raise HTTPException(503, "Metadata job database is unavailable.") from exc
    background_tasks.add_task(
        run_metadata_job, jobs, collection.id, job["job_id"], store
    )
    return InsertDataResponse(
        status="accepted",
        message="Metadata update job accepted.",
        job_id=job["job_id"],
        job_ids=[job["job_id"]],
    )


# --------------------------------------------------------------------------- #
#  POST /insert-data                                                          #
# --------------------------------------------------------------------------- #


@router.post(
    "/insert-data",
    response_model=InsertDataResponse,
    status_code=202,
    responses=error_responses(400, 403, 404, 413, 422, 500, 502, 503),
    tags=["Bulk Indexing"],
)
async def insert_data(request: InsertDataRequest, background_tasks: BackgroundTasks):
    """
    Initiate bulk insert of Parquet files into the selected vector store.

    This endpoint validates the Parquet schema against the collection schema and
    starts asynchronous bulk insert jobs for the provided files. LanceDB checks
    row values inside each job; a later invalid batch fails that job and leaves
    earlier committed batches available for an idempotent retry.

    Args:
        request: InsertDataRequest containing collection name, parquet file paths,
                and optional authentication credentials.

    Returns:
        InsertDataResponse with status "success" and all job IDs for tracking.

    Raises:
        HTTPException:
            - 404 if collection doesn't exist or files not found
            - 400 if schema validation fails or pipeline is disabled
            - 500 if the vector store fails to return a job ID
    """
    # Validate every path and the endpoint before schema reads or job creation.
    # fsspec otherwise accepts local files, HTTP and chained protocols here.
    try:
        validate_s3_paths(request.parquet_paths)
        validate_s3_endpoint(request.endpoint_url)
    except FetchPolicyError as error:
        raise HTTPException(400, str(error)) from error

    if request.mode == "metadata_update":
        return await run_in_threadpool(
            submit_metadata_update, request, background_tasks
        )

    pipeline = _resolve_pipeline(request.collection_name)
    reject_external_vectors(pipeline.id)
    if pipeline.id == PYRAMIDAL_PIPELINE:
        raise HTTPException(422, PREEMBEDDED_ERROR)
    store = _get_milvus_store(pipeline)
    if store is None:
        raise HTTPException(400, "Pipeline has no supported vector document store")

    safe_coll = create_safe_name(request.collection_name)
    opts = build_storage_options(
        request.access_key, request.secret_key, request.endpoint_url
    )
    camera_config = (
        get_multicamera_config(get_collections(request.collection_name))
        if pipeline.id == MULTICAMERA_PIPELINE
        else None
    )

    is_lance = is_lance_document_store(store)
    if is_lance:
        try:
            opts = guarded_s3_storage_options(opts)
        except FetchPolicyError as error:
            raise HTTPException(400, str(error)) from error
    staging = None
    job_ids = []
    try:
        if is_lance:
            import_paths = request.parquet_paths
        else:
            staging = MilvusImportStaging()
            # Cheap source reads reject invalid later files before the first
            # large copy. Revalidate the immutable staged bytes after copying;
            # a caller can replace a source between these two reads.
            for source_path in request.parquet_paths:
                try:
                    await validate_parquet_schema(
                        source_path,
                        safe_coll,
                        opts,
                        store.client._using,
                        open_file=staging.open_source,
                    )
                    if camera_config is not None:
                        await validate_multicamera_parquet(
                            source_path,
                            camera_config,
                            opts,
                            open_file=staging.open_source,
                        )
                except (MilvusServiceError, InputValidationError, ValueError) as exc:
                    raise HTTPException(400, str(exc)) from exc
            copy_task = asyncio.create_task(
                asyncio.to_thread(staging.copy, request.parquet_paths, opts)
            )
            try:
                import_paths = await asyncio.shield(copy_task)
            except asyncio.CancelledError:
                # A worker thread keeps copying after its caller is cancelled.
                # Join it before finally removes its objects, so no later write
                # can recreate a supposedly cleaned staging object.
                while not copy_task.done():
                    try:
                        await asyncio.shield(copy_task)
                    except asyncio.CancelledError:
                        continue
                    except Exception:
                        break
                if not copy_task.cancelled():
                    copy_task.exception()  # Consume failures while preserving cancellation.
                raise

        # Validate the complete batch before submission. Milvus validates the
        # staged snapshot, never a second read of the mutable source object.
        for path in import_paths:
            try:
                if is_lance:
                    await asyncio.to_thread(
                        store.validate_parquet_file, path, safe_coll, opts
                    )
                else:
                    await validate_parquet_schema(
                        path,
                        safe_coll,
                        {},
                        store.client._using,
                        open_file=staging.open,
                    )
                if camera_config is not None:
                    await validate_multicamera_parquet(
                        path,
                        camera_config,
                        opts,
                        **({"open_file": staging.open} if staging else {}),
                    )
            except (MilvusServiceError, InputValidationError, ValueError) as exc:
                raise HTTPException(400, str(exc)) from exc
            except FileNotFoundError as exc:
                raise HTTPException(404, "Parquet file not found.") from exc
            except PermissionError as exc:
                raise HTTPException(403, "Source Parquet access was denied.") from exc

        for path in import_paths:
            if staging:
                # A timeout can mean the server accepted a job. Keep every
                # staged object once submission begins, even if no ID returns.
                staging.retain = True
                file_path = validate_s3_paths([path])[0]
                options = {}
            else:
                file_path, options = path, opts
            try:
                job_id = await asyncio.to_thread(
                    store.bulk_insert_files,
                    collection_name=safe_coll,
                    file_paths=[file_path],
                    **options,
                )
                if not job_id:
                    if not staging:
                        raise HTTPException(500, "Vector store did not return a job ID")
                    raise MilvusException(message="No import ID returned")
            except Exception as exc:
                if not staging:
                    raise
                # PyMilvus can propagate raw gRPC errors, FutureTimeoutError,
                # and other transport exceptions. Catch only the submission
                # boundary; never imply accepted jobs were rolled back.
                raise HTTPException(
                    502,
                    {
                        "message": "Milvus import submission failed; check accepted jobs before retrying.",
                        "job_ids": [str(job_id) for job_id in job_ids],
                    },
                ) from exc
            job_ids.append(job_id)
    except FetchPolicyError as exc:
        raise HTTPException(400, str(exc)) from exc
    except ImportStagingError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc
    finally:
        if staging:
            await asyncio.to_thread(staging.cleanup)

    return InsertDataResponse(
        status="success",
        message="Data insertion started",
        job_id=str(job_ids[0]),
        job_ids=[str(job_id) for job_id in job_ids],
    )


# --------------------------------------------------------------------------- #
#  GET /job-status/{job_id}                                                   #
# --------------------------------------------------------------------------- #


# shared mapping (move to a constants.py if you like)
BULK_STATE_MAP = {
    BulkInsertState.ImportPending: "pending",
    BulkInsertState.ImportStarted: "in_progress",
    BulkInsertState.ImportPersisted: "persisted",
    BulkInsertState.ImportCompleted: "completed",
    BulkInsertState.ImportFailed: "failed",
    BulkInsertState.ImportFailedAndCleaned: "failed_cleaned",
    BulkInsertState.ImportUnknownState: "unknown",
}


@router.get(
    "/job-status/{job_id}",
    response_model=JobStatusResponse | MetadataJobResponse,
    tags=["Bulk Indexing"],
    summary="Get status of a bulk-insert job (searches all pipelines)",
    responses=error_responses(404, 422, 503),
)
async def job_status(job_id: str):
    """Read an integer vector-import ID or UUID metadata-update ID."""
    if not job_id.isdecimal():
        try:
            metadata_id = str(UUID(job_id))
        except ValueError as exc:
            raise HTTPException(
                422, "Expected an integer import ID or UUID metadata job ID."
            ) from exc
        try:
            job = await run_in_threadpool(get_metadata_jobs().get_by_id, metadata_id)
            return MetadataJobResponse(**job)
        except MetadataJobNotFound as exc:
            raise HTTPException(404, str(exc)) from exc
        except psycopg2.Error as exc:
            raise HTTPException(503, "Metadata job database is unavailable.") from exc
    for pipe in enabled_pipelines.values():
        store = _get_milvus_store(pipe)
        if not store:
            continue  # pipeline without Milvus

        try:
            # Both stores perform blocking I/O. Keep the event loop responsive
            # while the bounded Milvus RPC or Lance metadata lookup runs.
            st = await run_in_threadpool(store.get_bulk_insert_state, int(job_id))
        except KeyError:
            continue
        except ValueError as exc:
            raise HTTPException(422, "Bulk insert job ID must be an integer") from exc
        except MilvusException as e:
            # Not found in this store: try the next pipeline. Database errors
            # must not leak internal addresses or be mistaken for missing jobs.
            message = str(e).lower()
            if any(
                missing in message
                for missing in ("can't find task", "import job does not exist")
            ):
                continue
            logger.warning("Bulk insert status unavailable in pipeline %s", pipe.id)
            raise HTTPException(503, "Bulk insert job status is unavailable") from e

        # found → translate state and return
        return JobStatusResponse(
            job_id=job_id,
            status=BULK_STATE_MAP.get(st.state, "unknown"),
            details=(
                getattr(st, "failed_reason", None)
                or (
                    getattr(st, "stage", None)
                    if is_lance_document_store(store)
                    else None
                )
                or getattr(st, "state_name", str(st.state))
            ),
            progress=getattr(st, "progress", None),
            collection_name=getattr(st, "collection_name", None),
        )

    # exhausted all pipelines
    raise HTTPException(404, f"Bulk insert job {job_id} not found")


@router.post(
    "/job-status/{job_id}/retry",
    status_code=202,
    response_model=InsertDataResponse,
    responses=error_responses(400, 404, 409, 422, 503),
    tags=["Bulk Indexing"],
)
def retry_metadata_update(job_id: UUID, background_tasks: BackgroundTasks):
    """Resume a failed/interrupted metadata job from its saved Parquet checkpoint."""
    jobs = get_metadata_jobs()
    try:
        previous = jobs.get_by_id(str(job_id))
        collection, store = get_metadata_target(previous["collection_id"])
        job = jobs.retry(
            collection.id,
            str(job_id),
            collection_generation=_metadata_collection_generation(collection.id, store),
        )
    except MetadataJobNotFound as exc:
        raise HTTPException(404, str(exc)) from exc
    except MetadataJobConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except psycopg2.Error as exc:
        raise HTTPException(503, "Metadata job database is unavailable.") from exc
    background_tasks.add_task(
        run_metadata_job, jobs, collection.id, job["job_id"], store
    )
    return InsertDataResponse(
        status="accepted",
        message="Metadata update retry accepted.",
        job_id=job["job_id"],
        job_ids=[job["job_id"]],
    )


# --------------------------------------------------------------------------- #
#  GET /jobs                                                                  #
# --------------------------------------------------------------------------- #


@router.get(
    "/jobs",
    response_model=list[JobDetail],
    tags=["Bulk Indexing"],
    summary="List recent bulk-insert jobs across *all* pipelines",
)
async def list_jobs(
    limit: int | None = None,
    collection_name: str | None = None,
):
    """
    List bulk insert jobs across all enabled pipelines.

    This endpoint queries all Milvus stores across enabled pipelines to gather
    a comprehensive list of bulk insert jobs.

    Args:
        limit: Optional maximum number of jobs to return.
        collection_name: Optional filter to show jobs for a specific collection only.

    Returns:
        List of JobDetail objects containing job information including status,
        progress, collection name, and file paths.
    """
    safe_name = create_safe_name(collection_name) if collection_name else None
    mapping = {
        BulkInsertState.ImportPending: "pending",
        BulkInsertState.ImportStarted: "in_progress",
        BulkInsertState.ImportPersisted: "persisted",
        BulkInsertState.ImportCompleted: "completed",
        BulkInsertState.ImportFailed: "failed",
        BulkInsertState.ImportFailedAndCleaned: "failed_cleaned",
        BulkInsertState.ImportUnknownState: "unknown",
    }

    all_tasks: list[JobDetail] = []
    for pipe in enabled_pipelines.values():
        store = _get_milvus_store(pipe)
        if not store:
            continue  # pipeline without a Milvus store

        try:
            tasks = await asyncio.to_thread(
                store.list_bulk_insert_tasks,
                limit=limit,
                collection_name=safe_name,
            )
        except MilvusException as e:
            logger.warning("Milvus error listing tasks: %s", e)
            continue

        all_tasks.extend(
            JobDetail(
                job_id=str(t.task_id),
                status=mapping.get(t.state, "unknown"),
                details=(
                    getattr(t, "failed_reason", None)
                    or (
                        getattr(t, "stage", None)
                        if is_lance_document_store(store)
                        else None
                    )
                    or t.state_name
                ),
                progress=getattr(t, "progress", None),
                collection_name=t.collection_name,
                parquet_paths=t.files if isinstance(t.files, list) else [],
            )
            for t in tasks
            if t.task_id != 0  # Filter out invalid/stale tasks
        )

    # Multiple pipelines can share the same persistent bulk-job registry.
    all_tasks = list({task.job_id: task for task in all_tasks}.values())

    # Optionally trim the global limit
    if limit is not None:
        all_tasks = all_tasks[:limit]

    return all_tasks
