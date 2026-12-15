# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Caption management API endpoints.

Provides endpoints for:
- Individual caption upload
- Parquet file upload
- Bulk insert from S3 parquet paths (production-scale)
- Caption retrieval per clip
- Full-text keyword search
- Store statistics
- Query rewriting (LLM-based query expansion)
"""

import io
import logging
import os
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Any, Dict, List, Optional

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from fastapi import APIRouter, Body, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from src.visual_search.common.openapi_contract import (
    CaptionEntry,
    CaptionRewriteStatus,
    CaptionStatsResponse,
    CaptionUploadResponse,
    CaptionWriteResponse,
    error_responses,
)
from src.visual_search.common.remote_fetch import FetchPolicyError, validate_s3_paths
from src.visual_search.common.s3_import import (
    guarded_s3_storage_options,
    open_s3_import,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/captions", tags=["Captions"])

_CAPTION_PG_URL = os.getenv("CAPTION_PG_URL", "")
_caption_store = None
_caption_store_lock = Lock()
_query_rewriter = None


def _get_store():
    global _caption_store
    if _caption_store is None:
        with _caption_store_lock:
            if _caption_store is None:
                if not _CAPTION_PG_URL:
                    raise HTTPException(
                        status_code=503,
                        detail="Caption FTS store not configured. Set CAPTION_PG_URL.",
                    )
                from src.haystack.components.caption.caption_fts_store import (
                    CaptionFTSStore,
                )

                _caption_store = CaptionFTSStore(_CAPTION_PG_URL)
    return _caption_store


def get_caption_store(collection_id=None):
    """Public accessor for the caption FTS store (used by the search route)."""
    store = _get_store()
    return store.for_collection(collection_id) if collection_id is not None else store


def _get_rewriter():
    global _query_rewriter
    if _query_rewriter is None:
        from src.haystack.components.caption.query_rewriter import (
            QueryRewriterComponent,
        )

        _query_rewriter = QueryRewriterComponent()
    return _query_rewriter


class CaptionUpload(BaseModel):
    clip_id: str
    caption: str
    model_name: str = "default"
    data_source: str = ""
    start_time: float = -1.0
    end_time: float = -1.0


class BulkCaptionInsertRequest(BaseModel):
    """Request to bulk-insert captions from S3 parquet files."""

    parquet_paths: List[str] = Field(
        ...,
        max_length=1000,
        description="List of up to 1000 S3 paths to parquet files with captions",
    )
    access_key: Optional[str] = Field(default=None, description="AWS access key for S3")
    secret_key: Optional[str] = Field(default=None, description="AWS secret key for S3")
    endpoint_url: Optional[str] = Field(
        default=None,
        description="Operator-approved S3 endpoint URL (for LocalStack, MinIO, etc.)",
    )
    model_name_override: Optional[str] = Field(
        default=None,
        description="Override model_name for all rows (uses parquet column if not set)",
    )
    data_source_override: Optional[str] = Field(
        default=None,
        description="Override data_source for all rows (uses parquet column if not set)",
    )


class BulkCaptionInsertResponse(BaseModel):
    status: str
    total_rows_inserted: int
    files_processed: int
    elapsed_seconds: float


class CaptionSearchRequest(BaseModel):
    query: str = Field(..., description="Keyword search query for captions")
    data_sources: Optional[List[str]] = Field(
        default=None, description="Filter by data sources"
    )
    extra_queries: Optional[List[str]] = Field(
        default=None,
        description="Additional queries for union search (query expansion)",
    )
    limit: int = Field(default=5000, ge=1, le=50000)


class CaptionSearchResponse(BaseModel):
    clip_ids: List[str]
    count: int


class QueryRewriteRequest(BaseModel):
    query: str = Field(..., description="Caption search query to expand")
    num_rewrites: int = Field(default=5, ge=1, le=20)


class QueryRewriteResponse(BaseModel):
    original: str
    rewrites: List[str]
    enabled: bool


@router.post(
    "/rewrite",
    summary="Expand caption query via LLM",
    description="Uses the shared Cosmos Reason microservice to expand a short caption "
    "query into related variants for improved recall.",
    response_model=QueryRewriteResponse,
)
async def rewrite_query(req: QueryRewriteRequest = Body(...)):
    rewriter = _get_rewriter()
    if not rewriter.enabled:
        return QueryRewriteResponse(original=req.query, rewrites=[], enabled=False)
    rewrites = rewriter.rewrite(req.query, num_rewrites=req.num_rewrites)
    return QueryRewriteResponse(original=req.query, rewrites=rewrites, enabled=True)


@router.get(
    "/rewrite/status",
    summary="Check if query rewriting is configured",
    responses={200: {"model": CaptionRewriteStatus}},
)
async def rewrite_status():
    return {"enabled": _get_rewriter().enabled}


def _read_caption_upload(contents: bytes) -> pd.DataFrame:
    """Validate uploaded bytes before constructing or writing the caption store."""
    try:
        df = pd.read_parquet(io.BytesIO(contents))
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=422, detail="Invalid Parquet upload.") from exc

    missing = {"clip_id", "summary"} - set(df.columns)
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"Missing required columns: {', '.join(sorted(missing))}.",
        )
    return df


@router.post(
    "/upload",
    summary="Upload captions from parquet file",
    description="Upload a parquet file with columns: clip_id, summary. "
    "Optionally: start_time, end_time. Invalid Parquet files or missing required "
    "columns return HTTP 422 before storage is accessed. The uploaded file is "
    "limited to 200 MiB (209715200 bytes); exceeding this returns HTTP 413. "
    "These captions are stored in PostgreSQL independently of vector collections.",
    responses={
        **error_responses(413, 422, 500, 503),
        200: {"model": CaptionUploadResponse},
    },
)
async def upload_caption_parquet(
    file: UploadFile = File(...),
    model_name: str = Query("default"),
    data_source: str = Query(""),
):
    # Cap upload size to prevent OOM DoS via multi-GB parquet uploads.
    # Streams in 1MB chunks and rejects with HTTP 413 if exceeded.
    MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 200 MB
    chunks = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Parquet upload exceeds limit of {MAX_UPLOAD_BYTES // (1024*1024)} MB.",
            )
        chunks.append(chunk)
    contents = b"".join(chunks)

    df = _read_caption_upload(contents)
    store = _get_store()
    store.insert_from_dataframe(df, model_name=model_name, data_source=data_source)
    return {"status": "ok", "rows_inserted": len(df)}


class _InvalidCaptionInput(ValueError):
    """Only decoder/row validation failures belong to the caller."""


class _CaptionImportLimit(ValueError):
    """An import exceeded an operator-configured resource budget."""


@dataclass(frozen=True)
class _CaptionImportLimits:
    file_bytes: int
    total_bytes: int
    decoded_bytes: int
    decoded_total_bytes: int
    rows: int

    @classmethod
    def from_environment(cls):
        values = {
            "file_bytes": ("CAPTION_IMPORT_MAX_FILE_BYTES", 200 * 1024 * 1024),
            "total_bytes": ("CAPTION_IMPORT_MAX_TOTAL_BYTES", 1024 * 1024 * 1024),
            "decoded_bytes": ("CAPTION_IMPORT_MAX_DECODED_BYTES", 128 * 1024 * 1024),
            "decoded_total_bytes": (
                "CAPTION_IMPORT_MAX_DECODED_TOTAL_BYTES",
                512 * 1024 * 1024,
            ),
            "rows": ("CAPTION_IMPORT_MAX_ROWS", 1_000_000),
        }
        limits = {
            key: int(os.getenv(name, default))
            for key, (name, default) in values.items()
        }
        if any(value <= 0 for value in limits.values()):
            raise ValueError("Caption import limits must be positive integers")
        return cls(**limits)


def _caption_input_error(error):
    # Arrow uses errno-less OSError for corrupt pages. Real filesystem errors
    # retain their server-error classification, as do every database exception.
    if isinstance(error, OSError) and error.errno is not None:
        raise error
    raise _InvalidCaptionInput(
        "Invalid caption Parquet data or column values."
    ) from error


def _caption_frames(path, limits):
    """Decode bounded batches, rejecting oversized row groups before allocation.

    Size batches using encoded bytes per row, retaining dictionary values until
    their expanded size has been checked. The conservative row-group admission
    bound can reject groups whose eventual decoded size would be smaller.
    """
    from src.haystack.components.caption.caption_fts_store import CaptionFTSStore

    try:
        with pq.ParquetFile(
            path,
            thrift_string_size_limit=limits.decoded_bytes,
            thrift_container_size_limit=100_000,
        ) as source:
            metadata = source.metadata
        # Arrow cannot read delta byte-array encodings into dictionaries.
        # Select supported columns from the footer before any page decoding;
        # unknown encodings retain the conservative non-dictionary path.
        dictionary_encodings = {
            "PLAIN",
            "RLE",
            "BIT_PACKED",
            "RLE_DICTIONARY",
            "PLAIN_DICTIONARY",
        }
        dictionary_columns = [
            metadata.schema.column(index).path
            for index in range(len(metadata.schema))
            if metadata.schema.column(index).physical_type == "BYTE_ARRAY"
            and all(
                set(metadata.row_group(group).column(index).encodings)
                <= dictionary_encodings
                for group in range(metadata.num_row_groups)
            )
        ]
        parquet = pq.ParquetFile(
            path,
            metadata=metadata,
            read_dictionary=dictionary_columns,
        )
    except (ValueError, TypeError, OSError) as error:
        _caption_input_error(error)
    with parquet:
        names = parquet.schema_arrow.names
        if not {"clip_id", "summary"}.issubset(names):
            raise _InvalidCaptionInput("Invalid caption Parquet data or column values.")
        columns = [
            name
            for name in names
            if name
            in {
                "clip_id",
                "summary",
                "model_name",
                "data_source",
                "start_time",
                "end_time",
            }
        ]
        fixed_width_bytes = 0
        for name in columns:
            kind = parquet.schema_arrow.field(name).type
            if pa.types.is_nested(kind):
                raise _InvalidCaptionInput(
                    "Caption columns must contain scalar values."
                )
            if pa.types.is_fixed_size_binary(kind) or pa.types.is_decimal(kind):
                # Null fixed-width values still reserve the full Arrow width,
                # which their encoded page sizes need not account for.
                fixed_width_bytes += kind.byte_width
        if parquet.metadata.num_rows > limits.rows:
            raise _CaptionImportLimit("Caption import exceeds the row budget.")
        # Fixed-width binary can also expand from dictionary pages, but Arrow
        # only supports preserving dictionaries for BYTE_ARRAY columns.
        conservative_decode = any(
            metadata.schema.column(index).physical_type
            in {"BYTE_ARRAY", "FIXED_LEN_BYTE_ARRAY"}
            and metadata.schema.column(index).path in columns
            and metadata.schema.column(index).path not in dictionary_columns
            for index in range(len(metadata.schema))
        )
        for group_index in range(parquet.num_row_groups):
            group = parquet.metadata.row_group(group_index)
            encoded = sum(
                group.column(index).total_uncompressed_size
                for index in range(group.num_columns)
                if group.column(index).path_in_schema in columns
            )
            # Six scalar columns at most; allow both Arrow and Python buffers.
            group_bound = 8 * max(encoded, 1) + 256 * len(columns)
            if group_bound > limits.decoded_bytes:
                raise _CaptionImportLimit(
                    "Caption Parquet row group exceeds the decoded-memory budget; "
                    "write smaller row groups or increase CAPTION_IMPORT_MAX_DECODED_BYTES."
                )
            rows = max(group.num_rows, 1)
            per_row_bound = 8 * max((encoded + rows - 1) // rows, 1) + 256 * len(
                columns
            )
            if conservative_decode:
                # A column omitted above is decoded directly in every group,
                # including groups that happen to use dictionary encoding.
                per_row_bound = group_bound
            per_row_bound += 8 * fixed_width_bytes
            if per_row_bound > limits.decoded_bytes:
                raise _CaptionImportLimit(
                    "Caption row exceeds the decoded-memory budget."
                )
            batch_size = min(2000, max(1, limits.decoded_bytes // per_row_bound))
            batches = parquet.iter_batches(
                batch_size=batch_size,
                row_groups=[group_index],
                columns=columns,
                use_threads=False,
            )
            while True:
                try:
                    batch = next(batches)
                    if batch.nbytes > limits.decoded_bytes:
                        raise _CaptionImportLimit(
                            "Caption batch exceeds the decoded-memory budget."
                        )
                    # Footer averages do not bound repeated dictionary values.
                    # Use the longest value without expanding it to cap each
                    # frame, including UTF-8/Python and per-cell overhead.
                    row_bytes = 0
                    for column in batch.columns:
                        if pa.types.is_dictionary(column.type):
                            row_bytes += 8 + (
                                pc.max(pc.binary_length(column.dictionary)).as_py() or 0
                            )
                        else:
                            row_bytes += (
                                column.nbytes + batch.num_rows - 1
                            ) // batch.num_rows
                    del column
                    per_row_bound = 8 * row_bytes + 256 * batch.num_columns
                    frame_rows = (limits.decoded_bytes - batch.nbytes) // per_row_bound
                    if frame_rows < 1:
                        raise _CaptionImportLimit(
                            "Caption batch exceeds the decoded-memory budget."
                        )
                    for start in range(0, batch.num_rows, frame_rows):
                        part = batch.slice(start, frame_rows)
                        decoded = pa.RecordBatch.from_arrays(
                            [
                                (
                                    column.dictionary_decode()
                                    if pa.types.is_dictionary(column.type)
                                    else column
                                )
                                for column in part.columns
                            ],
                            names=batch.schema.names,
                        )
                        if batch.nbytes + decoded.nbytes > limits.decoded_bytes:
                            raise _CaptionImportLimit(
                                "Caption batch exceeds the decoded-memory budget."
                            )
                        frame = decoded.to_pandas()
                        if (
                            batch.nbytes
                            + decoded.nbytes
                            + frame.memory_usage(index=True, deep=True).sum()
                            > limits.decoded_bytes
                        ):
                            raise _CaptionImportLimit(
                                "Caption batch exceeds the decoded-memory budget."
                            )
                        CaptionFTSStore.validate_dataframe(frame)
                        del decoded, part
                        yield frame
                        del frame
                except StopIteration:
                    break
                except _CaptionImportLimit:
                    raise
                except (ValueError, TypeError, OSError) as error:
                    _caption_input_error(error)
                del batch


def _stage_and_import_captions(req, storage_options):
    """Own staging, decoding, the writer lock, transaction and cleanup in a worker."""
    limits = _CaptionImportLimits.from_environment()
    total_rows = total_bytes = total_decoded_bytes = 0
    with TemporaryDirectory(prefix="cvds-caption-import-") as directory:
        staged = []
        for index, path in enumerate(req.parquet_paths):
            local_path = Path(directory) / f"{index}.parquet"
            file_bytes = 0
            with ExitStack() as stack:
                try:
                    stream = stack.enter_context(open_s3_import(path, storage_options))
                except FileNotFoundError as error:
                    raise _InvalidCaptionInput(
                        "A caption source file does not exist."
                    ) from error
                # Only missing remote objects are input errors. A missing local
                # staging directory or other filesystem failure remains a 500.
                output = stack.enter_context(local_path.open("wb"))
                while True:
                    # Never write beyond either cap, even if S3 omits/lies about size.
                    remaining = min(
                        limits.file_bytes - file_bytes, limits.total_bytes - total_bytes
                    )
                    try:
                        chunk = stream.read(min(1024 * 1024, remaining + 1))
                    except FileNotFoundError as error:
                        raise _InvalidCaptionInput(
                            "A caption source file does not exist."
                        ) from error
                    if not chunk:
                        break
                    file_bytes += len(chunk)
                    total_bytes += len(chunk)
                    if (
                        file_bytes > limits.file_bytes
                        or total_bytes > limits.total_bytes
                    ):
                        raise _CaptionImportLimit(
                            "Caption import exceeds the per-file or total staging budget."
                        )
                    output.write(chunk)
            model_name = req.model_name_override or "default"
            data_source = req.data_source_override or ""
            first = True
            for frame in _caption_frames(local_path, limits):
                if first and not frame.empty:
                    if not req.model_name_override and "model_name" in frame:
                        model_name = frame["model_name"].iloc[0]
                        if pd.isna(model_name):
                            raise _InvalidCaptionInput(
                                "Invalid caption Parquet data or column values."
                            )
                    if not req.data_source_override and "data_source" in frame:
                        data_source = frame["data_source"].iloc[0]
                    first = False
                total_decoded_bytes += int(
                    frame.memory_usage(index=True, deep=True).sum()
                )
                if total_decoded_bytes > limits.decoded_total_bytes:
                    raise _CaptionImportLimit(
                        "Caption import exceeds the total decoded-data budget."
                    )
                total_rows += len(frame)
                if total_rows > limits.rows:
                    raise _CaptionImportLimit("Caption import exceeds the row budget.")
                del frame
            staged.append((local_path, model_name, data_source))

        def frames():
            for path, model_name, data_source in staged:
                for frame in _caption_frames(path, limits):
                    yield frame, model_name, data_source
                    del frame

        # Storage initialization, lock waits and all transaction I/O stay in this
        # worker. No source is reopened after writing begins.
        _get_store().insert_from_dataframes(frames())
    return total_rows


@router.post(
    "/bulk-insert",
    summary="Bulk insert captions from S3 parquet",
    description="Stage and validate every S3 parquet file, then atomically import "
    "all captions and their search index off the event loop. A failed request leaves "
    "no partial import. Invalid input or a missing S3 object returns HTTP 422; staging, row or decoded-memory "
    "budget violations return HTTP 413. Operational source/storage failures remain server errors.",
    response_model=BulkCaptionInsertResponse,
    responses={
        **error_responses(400, 413, 422, 500, 503),
        413: {
            **error_responses(413)[413],
            "description": "The caption import exceeds a resource budget: per-file bytes, "
            "total staged-data bytes, per-batch or total decoded-memory, or rows.",
        },
    },
)
async def bulk_insert_captions(req: BulkCaptionInsertRequest = Body(...)):
    t0 = time.time()
    storage_options = {}
    if req.access_key and req.secret_key:
        storage_options["key"] = req.access_key
        storage_options["secret"] = req.secret_key
    if req.endpoint_url:
        storage_options["client_kwargs"] = {"endpoint_url": req.endpoint_url}

    # Reject unsafe protocols/hosts before opening storage or the first object.
    try:
        validate_s3_paths(req.parquet_paths)
        storage_options = guarded_s3_storage_options(storage_options)
        total_rows = await run_in_threadpool(
            _stage_and_import_captions, req, storage_options
        )
    except FetchPolicyError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except _CaptionImportLimit as error:
        raise HTTPException(status_code=413, detail=str(error)) from error
    except _InvalidCaptionInput as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except HTTPException:
        raise
    except Exception as error:
        logger.error("Caption bulk import failed (%s)", type(error).__name__)
        raise HTTPException(
            status_code=500,
            detail="Failed to process parquet. See server logs for details.",
        ) from error
    logger.info(
        "Bulk inserted %d captions from %d files", total_rows, len(req.parquet_paths)
    )
    return BulkCaptionInsertResponse(
        status="success",
        total_rows_inserted=total_rows,
        files_processed=len(req.parquet_paths),
        elapsed_seconds=round(time.time() - t0, 2),
    )


@router.post(
    "/",
    summary="Add individual caption",
    description="Add a single caption for a clip in PostgreSQL. "
    "This does not create semantic caption vectors in a vector collection.",
    responses={
        **error_responses(422, 500, 503),
        200: {"model": CaptionWriteResponse},
    },
)
async def add_caption(caption: CaptionUpload = Body(...)):
    store = _get_store()
    store.insert_captions(
        clip_id=caption.clip_id,
        caption=caption.caption,
        model_name=caption.model_name,
        data_source=caption.data_source,
        start_time=caption.start_time,
        end_time=caption.end_time,
    )
    return {"status": "ok", "clip_id": caption.clip_id}


# NOTE: static routes (e.g. /stats) MUST be declared before the dynamic
# /{clip_id} route, otherwise FastAPI matches "stats" as a clip_id.
@router.get(
    "/stats",
    summary="Caption store statistics",
    description="Returns total caption count and unique clip count.",
    responses={
        **error_responses(500, 503),
        200: {"model": CaptionStatsResponse},
    },
)
async def caption_stats() -> Dict[str, int]:
    store = _get_store()
    return store.count()


@router.get(
    "/{clip_id}",
    summary="Get captions for a clip",
    description="Returns captions grouped by model name. Unknown clips return "
    "HTTP 200 with an empty object, or {model_name: []} when model_name is supplied. "
    "Unknown start/end times are null.",
    responses={
        **error_responses(422, 500, 503),
        200: {"model": Dict[str, List[CaptionEntry]]},
    },
)
async def get_captions(
    clip_id: str,
    model_name: Optional[str] = Query(None),
) -> Dict[str, Any]:
    store = _get_store()
    return store.get(clip_id, model_name=model_name)


@router.post(
    "/search",
    summary="Search captions by keyword",
    description="PostgreSQL full-text keyword search over captions. "
    "Supports BM25-like ranking, phrase matching, data-source filtering, "
    "and query expansion. Incomplete Boolean expressions return HTTP 422. This endpoint has no collection or semantic search dependency and returns an empty result when no captions match. Use /collections/{collection_id}/search with caption_semantic_query for semantic search; that route returns 404 for missing collections.",
    response_model=CaptionSearchResponse,
    responses=error_responses(422, 500, 503),
)
async def search_captions(req: CaptionSearchRequest = Body(...)):
    from src.haystack.components.caption.caption_fts_store import InvalidCaptionQuery

    store = await run_in_threadpool(_get_store)
    try:
        if req.extra_queries:
            queries = list(dict.fromkeys([req.query] + list(req.extra_queries)))
            clip_ids = await run_in_threadpool(
                store.multi_search,
                queries,
                limit=req.limit,
                data_sources=req.data_sources,
            )
        else:
            clip_ids = await run_in_threadpool(
                store.search, req.query, limit=req.limit, data_sources=req.data_sources
            )
    except InvalidCaptionQuery as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return CaptionSearchResponse(clip_ids=clip_ids, count=len(clip_ids))
