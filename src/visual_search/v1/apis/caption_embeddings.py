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

"""Caption embedding ingestion endpoints.

These endpoints embed caption text into a column of the Lance base table or
the existing Milvus companion collection, and synchronize keyword captions.
"""

from __future__ import annotations

import io
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import APIRouter, Body, File, HTTPException, Query, UploadFile
from pyarrow import ArrowInvalid
from pydantic import BaseModel, Field
from pymilvus import DataType, MilvusClient
from starlette.concurrency import run_in_threadpool

from haystack.dataclasses import Document
from src.haystack.components.caption.caption_embedding_nim_client import (
    CaptionEmbeddingNIMClient,
    CaptionEmbeddingNIMError,
    CaptionEmbeddingNIMUnavailableError,
    CaptionEmbeddingNIMValidationError,
)
from src.haystack.components.caption.caption_embedding_provenance import (
    CaptionEmbeddingProvenanceError,
    CaptionEmbeddingProvenanceUnavailableError,
    caption_embedding_scope,
    embedding_provenance,
    has_caption_vectors,
    require_embedding_provenance,
)
from src.haystack.components.caption.caption_identity import fetch_caption_matches
from src.haystack.components.caption.collection_lifecycle import (
    caption_collection_lifecycle,
)
from src.haystack.components.milvus.document_store import (
    ID_FIELD,
    VECTOR_FIELD,
    MilvusDocumentStore,
)
from src.haystack.components.vector_store import (
    is_lance_document_store,
    is_vector_document_store,
)
from src.visual_search.common.apis.collections import GetCollectionModel
from src.visual_search.common.caption_deletion import clear_milvus_caption_metadata
from src.visual_search.common.db_models import get_collections
from src.visual_search.common.models import Collection
from src.visual_search.common.openapi_contract import error_responses
from src.visual_search.common.pipelines import (
    get_document_stores,
    get_pipeline_by_collection,
)
from src.visual_search.common.remote_fetch import FetchPolicyError, validate_s3_paths
from src.visual_search.common.s3_import import (
    guarded_s3_storage_options,
    open_s3_import,
)
from src.visual_search.exceptions import InputValidationError
from src.visual_search.v1.apis.utils.milvus_utils import (
    build_storage_options,
    create_safe_name,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/collections/{collection_id}/caption-embeddings",
    tags=["Captions"],
)

CAPTION_INGEST_CONTRACT = (
    "Parquet rows require nonblank clip_id and caption columns. "
    "Field limits in characters are clip_id=255, caption=8192, model_name=128, "
    "and data_source=512; invalid rows return HTTP 400. "
    "Each base document accepts one caption identity per upload batch; multiple "
    "aliases targeting the same document return HTTP 409. "
    "Both backends require clip IDs to resolve to existing documents in this "
    "collection. Resolution prefers metadata clip_id, then document ID, then "
    "an unambiguous source_id, filename, video_id or parent_clip_id alias. "
    "Unknown or ambiguous IDs reject the whole request with HTTP 409 before "
    "embedding or storage writes. LanceDB stores vectors on visual rows; "
    "Milvus uses a collection-specific companion. Deleting a collection "
    "removes its caption vectors; a re-created collection must re-upload them. "
    "Successful ingestion also synchronizes caption text into the selected "
    "collection's owned PostgreSQL caption store. "
    "Pending caption deletion blocks ingestion with HTTP 409 until DELETE "
    "is retried successfully. "
    "HTTP 409 rejects existing vectors with missing or mismatched service-written "
    "embedding provenance. Delete caption embeddings, change the configured "
    "provider/model, then re-upload all captions; model_name is a caption label, "
    "not provenance. "
)

MAX_CAPTION_EMBED_UPLOAD_BYTES = 500 * 1024 * 1024
READ_CHUNK_BYTES = 1024 * 1024
REQUIRED_PARQUET_COLUMNS = {"clip_id", "caption"}
CAPTION_EMBED_SUFFIX = "_caption_emb"
BASE_METADATA_SYNC_CHUNK_SIZE = 500
CAPTION_FIELD_MAX_LENGTHS = {
    "clip_id": 255,
    "caption": 8192,
    "model_name": 128,
    "data_source": 512,
}


class CaptionEmbeddingIngestResponse(BaseModel):
    status: str
    rows_indexed: int
    documents_metadata_updated: int
    keyword_caption_rows_inserted: int
    elapsed_seconds: float
    collection_id: str


class BulkCaptionEmbeddingInsertRequest(BaseModel):
    """Request to embed and insert captions from S3 parquet files."""

    parquet_paths: List[str] = Field(
        ..., description="S3 parquet paths with caption rows"
    )
    access_key: Optional[str] = Field(
        default=None, description="S3 access key for parquet reads"
    )
    secret_key: Optional[str] = Field(
        default=None, description="S3 secret key for parquet reads"
    )
    endpoint_url: Optional[str] = Field(
        default=None,
        description="Operator-approved S3 endpoint URL for compatible object stores",
    )
    model_name: Optional[str] = Field(
        default=None, description="Override model_name for rows without a column value"
    )
    data_source: Optional[str] = Field(
        default=None, description="Override data_source for rows without a column value"
    )


class BulkCaptionEmbeddingInsertResponse(BaseModel):
    status: str
    rows_indexed: int
    documents_metadata_updated: int
    keyword_caption_rows_inserted: int
    files_processed: int
    elapsed_seconds: float
    collection_id: str
    failed_paths: List[str] = Field(default_factory=list)


class DeleteCaptionEmbeddingsResponse(BaseModel):
    status: str
    collection_id: str
    dropped_collection: Optional[str] = None
    cleared_field: Optional[str] = None
    rows_cleared: Optional[int] = None
    documents_metadata_cleared: int = Field(
        default=0,
        description="Base rows whose caption text was cleared by this attempt.",
    )
    keyword_caption_rows_deleted: int = Field(
        default=0,
        description="Owned keyword rows removed by the operation, retained across retries.",
    )
    keyword_clips_deleted: int = Field(
        default=0, description="Owned keyword clip aggregates removed by the operation."
    )


@dataclass(frozen=True)
class CaptionEmbeddingIngestResult:
    rows_indexed: int
    documents_metadata_updated: int
    keyword_caption_rows_inserted: int


def _companion_collection_name(collection: Collection) -> str:
    return f"{create_safe_name(collection.id)}{CAPTION_EMBED_SUFFIX}"


def _store_using(document_store: MilvusDocumentStore) -> str:
    return getattr(document_store, "using_alias", document_store.client._using)


def _get_caption_embedding_client() -> CaptionEmbeddingNIMClient:
    try:
        return CaptionEmbeddingNIMClient()
    except CaptionEmbeddingNIMValidationError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid caption embedding microservice configuration: {exc}",
        ) from exc


def _get_milvus_store(collection: Collection) -> MilvusDocumentStore:
    index_pipeline = get_pipeline_by_collection(collection).index_pipeline
    for document_store in get_document_stores(index_pipeline):
        if is_vector_document_store(document_store):
            return document_store
    raise HTTPException(
        status_code=500,
        detail=f"Collection {collection.id} does not use a supported vector document store.",
    )


def _get_caption_fts_store():
    db_url = os.getenv("CAPTION_PG_URL", "")
    if not db_url:
        raise HTTPException(
            status_code=503,
            detail="Caption FTS store not configured. Set CAPTION_PG_URL.",
        )
    from src.haystack.components.caption.caption_fts_store import CaptionFTSStore

    try:
        return CaptionFTSStore(db_url)
    except Exception as exc:
        logger.exception("Failed to initialize caption FTS store")
        raise HTTPException(
            status_code=503,
            detail="Caption FTS store unavailable.",
        ) from exc


def _close_caption_fts_store(store: Any) -> None:
    close = getattr(getattr(store, "conn", None), "close", None)
    if callable(close):
        close()


def _validate_caption_dataframe(df: pd.DataFrame) -> None:
    missing_columns = sorted(REQUIRED_PARQUET_COLUMNS.difference(df.columns))
    if missing_columns:
        raise HTTPException(
            status_code=400,
            detail=f"Parquet is missing required columns: {', '.join(missing_columns)}",
        )

    null_required = [
        column for column in REQUIRED_PARQUET_COLUMNS if df[column].isna().any()
    ]
    if null_required:
        raise HTTPException(
            status_code=400,
            detail=(
                "Parquet contains null values in required columns: "
                f"{', '.join(sorted(null_required))}"
            ),
        )

    blank_required = [
        column
        for column in REQUIRED_PARQUET_COLUMNS
        if df[column].astype(str).str.strip().eq("").any()
    ]
    if blank_required:
        raise HTTPException(
            status_code=400,
            detail=(
                "Parquet contains blank values in required columns: "
                f"{', '.join(sorted(blank_required))}"
            ),
        )


def _validate_caption_metadata_lengths(
    df: pd.DataFrame,
    *,
    model_name: str,
    data_source: str,
) -> None:
    for index, row in df.iterrows():
        values = {
            "clip_id": str(row["clip_id"]),
            "caption": str(row["caption"]),
            "model_name": _column_value_or_default(row, "model_name", model_name),
            "data_source": _column_value_or_default(row, "data_source", data_source),
        }
        for field, value in values.items():
            max_length = CAPTION_FIELD_MAX_LENGTHS[field]
            if len(value) > max_length:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Row {index} field {field} exceeds Milvus VARCHAR "
                        f"limit of {max_length} characters."
                    ),
                )


def _validate_bulk_request(req: BulkCaptionEmbeddingInsertRequest) -> None:
    if not req.parquet_paths:
        raise HTTPException(
            status_code=400,
            detail="parquet_paths must contain at least one path.",
        )
    if any(not path or not path.strip() for path in req.parquet_paths):
        raise HTTPException(
            status_code=400,
            detail="parquet_paths cannot contain empty paths.",
        )
    if bool(req.access_key) != bool(req.secret_key):
        raise HTTPException(
            status_code=400,
            detail="access_key and secret_key must be provided together.",
        )


async def _read_upload_file(file: UploadFile) -> bytes:
    chunks: List[bytes] = []
    total = 0
    while True:
        chunk = await file.read(READ_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_CAPTION_EMBED_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=(
                    "Parquet upload exceeds limit of "
                    f"{MAX_CAPTION_EMBED_UPLOAD_BYTES // (1024 * 1024)} MB."
                ),
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _read_parquet_upload(contents: bytes) -> pd.DataFrame:
    try:
        df = pd.read_parquet(io.BytesIO(contents))
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Failed to read caption embedding parquet upload")
        raise HTTPException(status_code=400, detail="Invalid parquet upload.") from exc
    _validate_caption_dataframe(df)
    return df


def _read_parquet_path(path: str, storage_options: Dict[str, Any]) -> pd.DataFrame:
    try:
        with open_s3_import(path, storage_options) as stream:
            df = pd.read_parquet(stream)
    except FetchPolicyError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except FileNotFoundError as error:
        # s3fs translates missing S3 objects to FileNotFoundError, including
        # objects removed between opening the stream and a subsequent read.
        raise HTTPException(
            status_code=422, detail=f"Caption source file does not exist: {path}."
        ) from error
    except ArrowInvalid as error:
        # Decode errors are bad input. Transport/reader failures remain 5xx;
        # do not turn every exception from pandas into a malformed-file error.
        raise HTTPException(
            status_code=400, detail="Invalid parquet upload."
        ) from error
    except Exception as exc:
        if _is_credential_error(exc):
            raise HTTPException(
                status_code=403,
                detail="Unable to read parquet path with provided credentials.",
            ) from exc
        raise
    _validate_caption_dataframe(df)
    return df


def _is_credential_error(exc: Exception) -> bool:
    message = str(exc).lower()
    credential_markers = (
        "403",
        "accessdenied",
        "access denied",
        "forbidden",
        "invalidaccesskeyid",
        "signaturedoesnotmatch",
        "credentials",
    )
    return any(marker in message for marker in credential_markers)


def _ensure_companion_collection(
    document_store: MilvusDocumentStore,
    companion_name: str,
    embedding_dim: int,
) -> None:
    client = document_store.client
    if companion_name in client.list_collections():
        ownership = getattr(document_store, "owns_caption_companion", None)
        if callable(ownership) and not ownership(
            companion_name[: -len(CAPTION_EMBED_SUFFIX)]
        ):
            raise HTTPException(
                status_code=409,
                detail="Caption companion name belongs to another collection.",
            )
        _validate_companion_dimension(client, companion_name, embedding_dim)
        return

    schema = MilvusClient.create_schema(
        auto_id=False,
        enable_dynamic_field=False,
        description="cvds:caption-owner:"
        + companion_name[: -len(CAPTION_EMBED_SUFFIX)],
    )
    schema.add_field(ID_FIELD, DataType.VARCHAR, is_primary=True, max_length=255)
    schema.add_field(VECTOR_FIELD, DataType.FLOAT_VECTOR, dim=embedding_dim)
    schema.add_field("clip_id", DataType.VARCHAR, max_length=255)
    schema.add_field("model_name", DataType.VARCHAR, max_length=128)
    schema.add_field("data_source", DataType.VARCHAR, max_length=512)

    client.create_collection(
        collection_name=companion_name,
        schema=schema,
        using=_store_using(document_store),
    )

    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name=VECTOR_FIELD,
        index_type="AUTOINDEX",
        metric_type=document_store.metric_type,
    )
    client.create_index(
        collection_name=companion_name,
        index_params=index_params,
        using=_store_using(document_store),
    )
    client.load_collection(
        collection_name=companion_name,
        using=_store_using(document_store),
    )


def _validate_companion_dimension(
    client: Any, companion_name: str, embedding_dim: int
) -> None:
    existing_dim = _existing_vector_dim(client, companion_name)
    if existing_dim is not None and existing_dim != embedding_dim:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Caption embedding collection {companion_name} has vector "
                f"dimension {existing_dim}, expected {embedding_dim}."
            ),
        )


def _existing_vector_dim(client: Any, collection_name: str) -> Optional[int]:
    try:
        description = client.describe_collection(collection_name=collection_name)
    except Exception as exc:
        logger.exception(
            "Failed to inspect caption embedding collection %s",
            collection_name,
        )
        raise HTTPException(
            status_code=500,
            detail=f"Failed to inspect caption embedding collection {collection_name}.",
        ) from exc

    fields = description.get("fields", []) if isinstance(description, dict) else []
    for field in fields:
        if not isinstance(field, dict) or field.get("name") != VECTOR_FIELD:
            continue
        params = field.get("params") if isinstance(field.get("params"), dict) else {}
        raw_dim = params.get("dim", field.get("dim"))
        if raw_dim is None:
            return None
        try:
            return int(raw_dim)
        except (TypeError, ValueError):
            return None
    return None


def _column_value_or_default(row: Any, column: str, default: str) -> str:
    if column not in row.index or pd.isna(row[column]):
        return default
    return str(row[column])


def _records_from_embeddings(
    df: pd.DataFrame,
    embeddings: List[List[float]],
    model_name: str,
    data_source: str,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for (_, row), embedding in zip(df.iterrows(), embeddings):
        clip_id = str(row["clip_id"])
        records.append(
            {
                ID_FIELD: clip_id,
                VECTOR_FIELD: embedding,
                "clip_id": clip_id,
                "model_name": _column_value_or_default(row, "model_name", model_name),
                "data_source": _column_value_or_default(
                    row, "data_source", data_source
                ),
            }
        )
    return records


def _semantic_caption_updates(
    df: pd.DataFrame,
    model_name: str,
) -> Dict[str, Dict[str, str]]:
    updates: Dict[str, Dict[str, str]] = {}
    for _, row in df.iterrows():
        clip_id = str(row["clip_id"])
        updates[clip_id] = {
            "caption": str(row["caption"]),
            "caption_model": _column_value_or_default(row, "model_name", model_name),
        }
    return updates


def _milvus_row_from_document(document: Document) -> Dict[str, Any]:
    if document.embedding is None:
        raise HTTPException(
            status_code=500,
            detail=(
                "Unable to update semantic caption metadata because the base "
                f"document {document.id} was read without an embedding."
            ),
        )

    embedding = (
        document.embedding.tolist()
        if hasattr(document.embedding, "tolist")
        else document.embedding
    )
    row: Dict[str, Any] = {
        ID_FIELD: document.id,
        VECTOR_FIELD: embedding,
    }
    if document.content is not None:
        row["content"] = document.content
    for key, value in (document.meta or {}).items():
        if value is not None:
            row[key] = value
    return row


def _sync_semantic_caption_metadata(
    *,
    collection: Collection,
    document_store: MilvusDocumentStore,
    df: pd.DataFrame,
    model_name: str,
) -> int:
    updates_by_clip_id = _semantic_caption_updates(df, model_name)
    if not updates_by_clip_id:
        return 0

    index_name = create_safe_name(collection.id)
    updated_documents: Dict[str, Document] = {}
    try:
        documents, matched_keys = fetch_caption_matches(
            document_store,
            index_name,
            updates_by_clip_id,
            return_embedding=True,
            chunk_size=BASE_METADATA_SYNC_CHUNK_SIZE,
            consistency_level="Strong",
        )
    except Exception as exc:
        logger.exception(
            "Failed to read base documents for semantic caption metadata sync"
        )
        raise HTTPException(
            status_code=500,
            detail="Failed to read base documents for semantic caption metadata sync.",
        ) from exc

    for document in documents:
        update = updates_by_clip_id[matched_keys[str(document.id)]]
        if document.meta is None:
            document.meta = {}
        document.meta["caption"] = update["caption"]
        document.meta["caption_model"] = update["caption_model"]
        updated_documents[document.id] = document

    if not updated_documents:
        logger.warning(
            "No base documents matched %d semantic caption rows in collection %s",
            len(updates_by_clip_id),
            collection.id,
        )
        return 0

    rows = [
        _milvus_row_from_document(document) for document in updated_documents.values()
    ]
    try:
        document_store.client.upsert(
            collection_name=index_name,
            data=rows,
            using=_store_using(document_store),
        )
    except Exception as exc:
        logger.exception("Failed to update semantic caption metadata in base Milvus")
        raise HTTPException(
            status_code=500,
            detail="Failed to update semantic caption metadata in base Milvus.",
        ) from exc
    return len(rows)


def _caption_keyword_rows(
    df: pd.DataFrame,
    *,
    model_name: str,
    data_source: str,
) -> pd.DataFrame:
    rows = []
    for _, row in df.iterrows():
        rows.append(
            {
                "clip_id": str(row["clip_id"]),
                # CaptionFTSStore keeps the historical caption upload shape.
                "summary": str(row["caption"]),
                "model_name": _column_value_or_default(row, "model_name", model_name),
                "data_source": _column_value_or_default(
                    row, "data_source", data_source
                ),
                "start_time": row.get("start_time", -1.0),
                "end_time": row.get("end_time", -1.0),
            }
        )
    return pd.DataFrame(rows)


def _sync_caption_keyword_index(
    *,
    df: pd.DataFrame,
    model_name: str,
    data_source: str,
    store: Optional[Any] = None,
) -> int:
    """Write uploaded captions into the Postgres keyword-caption index."""
    keyword_rows = _caption_keyword_rows(
        df,
        model_name=model_name,
        data_source=data_source,
    )
    if keyword_rows.empty:
        return 0

    rows_inserted = 0
    owns_store = store is None
    if store is None:
        store = _get_caption_fts_store()
    try:
        for (row_model_name, row_data_source), group in keyword_rows.groupby(
            ["model_name", "data_source"],
            sort=False,
        ):
            store.insert_from_dataframe(
                group[["clip_id", "summary", "start_time", "end_time"]],
                model_name=str(row_model_name),
                data_source=str(row_data_source),
            )
            rows_inserted += len(group)
    finally:
        if owns_store:
            _close_caption_fts_store(store)
    return rows_inserted


def _validate_caption_clip_ids(
    document_store: Any, collection: Collection, df: pd.DataFrame
) -> None:
    """Reject unresolved identities consistently before model calls or writes."""
    requested = list(dict.fromkeys(str(value) for value in df["clip_id"]))
    resolved_ids, duplicate_targets = set(), set()
    try:
        fetch_caption_matches(
            document_store,
            create_safe_name(collection.id),
            requested,
            chunk_size=BASE_METADATA_SYNC_CHUNK_SIZE,
            consistency_level="Strong",
            resolved_ids=resolved_ids,
            duplicate_targets=duplicate_targets,
        )
    except Exception as exc:
        logger.exception("Failed to validate caption identities in base collection")
        raise HTTPException(
            status_code=503,
            detail="Unable to validate caption clip IDs against the collection.",
        ) from exc
    missing = set(requested) - resolved_ids
    if missing:
        raise HTTPException(
            status_code=409,
            detail="Caption clip IDs do not match base documents: "
            + ", ".join(sorted(missing)[:10]),
        )

    if duplicate_targets:
        raise HTTPException(
            status_code=409,
            detail="Multiple caption IDs target the same base document. Use one caption identity per document.",
        )


def _ingest_dataframe(
    *,
    collection: Collection,
    df: pd.DataFrame,
    model_name: str,
    data_source: str,
    nim_client: Optional[CaptionEmbeddingNIMClient] = None,
) -> CaptionEmbeddingIngestResult:
    _validate_caption_dataframe(df)
    _validate_caption_metadata_lengths(
        df,
        model_name=model_name,
        data_source=data_source,
    )
    if df.empty:
        return CaptionEmbeddingIngestResult(
            rows_indexed=0,
            documents_metadata_updated=0,
            keyword_caption_rows_inserted=0,
        )

    document_store = _get_milvus_store(collection)
    collection_name = create_safe_name(collection.id)
    token_reader = getattr(document_store, "caption_collection_token", None)
    try:
        token = token_reader(collection_name) if callable(token_reader) else None
        with caption_collection_lifecycle(collection_name) as lifecycle_connection:
            if callable(token_reader):
                current = token_reader(collection_name)
                if current != token:
                    raise HTTPException(
                        status_code=409,
                        detail="Collection changed while caption upload was waiting. Retry using the current collection.",
                    )
                registered = get_collections(collection.id)
                if registered.created_at != collection.created_at:
                    raise HTTPException(
                        status_code=409,
                        detail="Collection changed since this caption upload started. Retry using the current collection.",
                    )
            return _ingest_dataframe_locked(
                collection=collection,
                document_store=document_store,
                df=df,
                model_name=model_name,
                data_source=data_source,
                nim_client=nim_client,
                lifecycle_connection=lifecycle_connection,
            )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Caption upload lifecycle failed")
        raise HTTPException(
            status_code=503, detail="Caption upload storage is unavailable."
        ) from exc


def _ingest_dataframe_locked(
    *,
    collection,
    document_store,
    df,
    model_name,
    data_source,
    nim_client,
    lifecycle_connection,
):
    # The lifecycle lock stays held through identity reads, inference, companion
    # creation, base metadata and keyword publication. Collection caption
    # mutation guards nest inside, in a distinct advisory-lock namespace.
    lance_generation = None
    if is_lance_document_store(document_store):
        lance_generation = document_store.caption_collection_generation(
            create_safe_name(collection.id)
        )
        if get_collections(collection.id).created_at != collection.created_at:
            raise HTTPException(
                status_code=409,
                detail="Collection changed since this caption upload started. Retry using the current collection.",
            )
    _validate_caption_clip_ids(document_store, collection, df)
    client = nim_client or _get_caption_embedding_client()
    index_name = create_safe_name(collection.id)
    caption_fts_store = _get_caption_fts_store()
    try:
        with caption_embedding_scope(
            collection.id, store=caption_fts_store, write=True
        ) as locked:
            if not is_lance_document_store(document_store):
                companion_name = _companion_collection_name(collection)
                if companion_name in document_store.client.list_collections():
                    # Failed uploads can leave an empty companion whose schema
                    # still belongs to the previous model. Validate it before
                    # rebinding provenance or sending captions for inference.
                    _validate_companion_dimension(
                        document_store.client, companion_name, client.embedding_dim
                    )
            require_embedding_provenance(
                locked,
                embedding_provenance(client, document_store),
                has_embeddings=has_caption_vectors(document_store, index_name),
                write=True,
            )
            embed_passages = getattr(client, "embed_passages", None)
            if embed_passages is None:
                embed_passages = client.embed_texts
            try:
                embeddings = embed_passages([str(caption) for caption in df["caption"]])
            except CaptionEmbeddingNIMUnavailableError as exc:
                raise HTTPException(
                    status_code=503,
                    detail="Caption embedding microservice unavailable.",
                ) from exc
            except CaptionEmbeddingNIMError as exc:
                logger.exception(
                    "Caption embedding microservice returned an ingestion error"
                )
                raise HTTPException(
                    status_code=503, detail="Caption embedding microservice failed."
                ) from exc

            if len(embeddings) != len(df):
                raise HTTPException(
                    status_code=503,
                    detail="Caption embedding microservice returned an unexpected number of embeddings.",
                )

            if lifecycle_connection is not None:
                # Reject a lost outer lifecycle-lock session before vector writes.
                with lifecycle_connection.cursor() as cursor:
                    cursor.execute("SELECT 1")
            # Inference can be slow. Confirm the lock's database session and
            # binding are still live before committing any vector writes.
            require_embedding_provenance(
                locked,
                embedding_provenance(client, document_store),
                has_embeddings=True,
            )
            records = _records_from_embeddings(df, embeddings, model_name, data_source)
            if is_lance_document_store(document_store):
                for record, caption in zip(records, df["caption"]):
                    record["caption"] = str(caption)
                try:
                    # Caption writers and deletion share the collection lock.
                    documents_metadata_updated = (
                        document_store.upsert_caption_embeddings(
                            create_safe_name(collection.id),
                            records,
                            client.embedding_dim,
                            expected_generation=lance_generation,
                        )
                    )
                except InputValidationError as exc:
                    raise HTTPException(status_code=409, detail=str(exc)) from exc
            else:
                companion_name = _companion_collection_name(collection)
                _ensure_companion_collection(
                    document_store, companion_name, client.embedding_dim
                )
                document_store.client.upsert(
                    collection_name=companion_name,
                    data=records,
                    using=_store_using(document_store),
                )
                documents_metadata_updated = _sync_semantic_caption_metadata(
                    collection=collection,
                    document_store=document_store,
                    df=df,
                    model_name=model_name,
                )
            keyword_caption_rows_inserted = _sync_caption_keyword_index(
                df=df,
                model_name=model_name,
                data_source=data_source,
                store=locked,
            )
    except (CaptionEmbeddingProvenanceError, InputValidationError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except CaptionEmbeddingProvenanceUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        _close_caption_fts_store(caption_fts_store)
    return CaptionEmbeddingIngestResult(
        rows_indexed=len(records),
        documents_metadata_updated=documents_metadata_updated,
        keyword_caption_rows_inserted=keyword_caption_rows_inserted,
    )


@router.post(
    "/upload",
    summary="Upload caption embeddings from parquet",
    response_model=CaptionEmbeddingIngestResponse,
    description=CAPTION_INGEST_CONTRACT
    + "The uploaded file is limited to 500 MiB (524288000 bytes); "
    "exceeding this returns HTTP 413.",
    responses=error_responses(400, 404, 409, 413, 422, 500, 503),
)
async def upload_caption_embeddings(
    file: UploadFile = File(...),
    model_name: str = Query("default"),
    data_source: str = Query(""),
    collection: Collection = GetCollectionModel,
):
    t0 = time.time()
    contents = await _read_upload_file(file)
    # Parsing, model requests, and lock acquisition are synchronous. Keep their
    # complete lifetime on one worker, including store creation and closure.
    return await run_in_threadpool(
        _upload_caption_embeddings, contents, collection, model_name, data_source, t0
    )


def _upload_caption_embeddings(
    contents: bytes,
    collection: Collection,
    model_name: str,
    data_source: str,
    t0: float,
):
    df = _read_parquet_upload(contents)
    ingest_result = _ingest_dataframe(
        collection=collection,
        df=df,
        model_name=model_name,
        data_source=data_source,
    )
    return CaptionEmbeddingIngestResponse(
        status="ok",
        rows_indexed=ingest_result.rows_indexed,
        documents_metadata_updated=ingest_result.documents_metadata_updated,
        keyword_caption_rows_inserted=ingest_result.keyword_caption_rows_inserted,
        elapsed_seconds=round(time.time() - t0, 2),
        collection_id=collection.id,
    )


@router.post(
    "/bulk-insert",
    summary="Bulk insert caption embeddings from S3 parquet",
    response_model=BulkCaptionEmbeddingInsertResponse,
    description=CAPTION_INGEST_CONTRACT
    + "Reads the supplied S3 Parquet paths. The HTTP file-upload byte cap "
    "does not apply to this JSON request.",
    responses=error_responses(400, 403, 404, 409, 422, 500, 503),
)
async def bulk_insert_caption_embeddings(
    req: BulkCaptionEmbeddingInsertRequest = Body(...),
    collection: Collection = GetCollectionModel,
):
    return await run_in_threadpool(_bulk_insert_caption_embeddings, req, collection)


def _bulk_insert_caption_embeddings(
    req: BulkCaptionEmbeddingInsertRequest,
    collection: Collection,
):
    _validate_bulk_request(req)
    t0 = time.time()
    storage_options = build_storage_options(
        access_key=req.access_key,
        secret_key=req.secret_key,
        endpoint_url=req.endpoint_url,
    )

    # Reject the entire batch before any file is read or model/store is acquired.
    try:
        validate_s3_paths(req.parquet_paths)
        storage_options = guarded_s3_storage_options(storage_options)
    except FetchPolicyError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    frames: List[pd.DataFrame] = []
    for path in req.parquet_paths:
        try:
            frames.append(_read_parquet_path(path, storage_options))
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception(
                "Failed to process caption embedding parquet path %s", path
            )
            raise HTTPException(
                status_code=500,
                detail=f"Failed to process caption embedding parquet path {path}.",
            ) from exc

    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    ingest_result = _ingest_dataframe(
        collection=collection,
        df=combined,
        model_name=req.model_name or "default",
        data_source=req.data_source or "",
    )

    elapsed_seconds = round(time.time() - t0, 2)
    return BulkCaptionEmbeddingInsertResponse(
        status="success",
        rows_indexed=ingest_result.rows_indexed,
        documents_metadata_updated=ingest_result.documents_metadata_updated,
        keyword_caption_rows_inserted=ingest_result.keyword_caption_rows_inserted,
        files_processed=len(req.parquet_paths),
        elapsed_seconds=elapsed_seconds,
        collection_id=collection.id,
    )


@router.delete(
    "",
    summary="Delete collection caption text and vectors",
    description="Remove caption vectors, caption text metadata, and collection-owned "
    "PostgreSQL keyword captions while preserving visual documents and other "
    "collections. "
    "Existing collections with no captions succeed. Incomplete deletions block "
    "new caption uploads until this operation is retried successfully. Global "
    "keyword-only caption records remain stored but are no longer used by this "
    "collection. A delete after a subsequent upload is a new deletion. "
    "Service-written embedding provenance is cleared only after native vector "
    "deletion completes. HTTP 409 requires retrying incomplete vector deletion "
    "before changing providers. "
    "HTTP 404 means the collection does not exist; HTTP 503 means cleanup "
    "is incomplete and DELETE must be retried before uploading captions.",
    response_model=DeleteCaptionEmbeddingsResponse,
    response_model_exclude_none=True,
    responses=error_responses(404, 409, 422, 500, 503),
)
async def delete_caption_embeddings(collection: Collection = GetCollectionModel):
    # Keep lock acquisition, native cleanup, and connection closure on one worker
    # thread; large deletes and lock waits must not block unrelated async requests.
    return await run_in_threadpool(_delete_caption_embeddings, collection)


def _delete_caption_embeddings(collection: Collection):
    document_store = _get_milvus_store(collection)
    caption_store = _get_caption_fts_store()
    try:
        with caption_store.for_collection(collection.id).mutation() as locked:
            if not is_lance_document_store(document_store):
                companion_name = _companion_collection_name(collection)
                ownership = getattr(document_store, "owns_caption_companion", None)
                if (
                    companion_name in document_store.client.list_collections()
                    and callable(ownership)
                    and not ownership(create_safe_name(collection.id))
                ):
                    raise HTTPException(
                        status_code=409,
                        detail="Caption companion name belongs to another collection.",
                    )
            manifest = locked.pending_delete()
            if manifest is None:
                manifest = locked.begin_delete({"collection_id": collection.id})
            result = {
                "status": "ok",
                "collection_id": collection.id,
                "keyword_caption_rows_deleted": manifest[
                    "keyword_caption_rows_deleted"
                ],
                "keyword_clips_deleted": manifest["keyword_clips_deleted"],
            }
            if is_lance_document_store(document_store):
                result.update(
                    document_store.clear_caption_data(create_safe_name(collection.id)),
                    cleared_field="caption_embedding",
                )
            else:
                result["documents_metadata_cleared"] = clear_milvus_caption_metadata(
                    document_store, create_safe_name(collection.id)
                )
                companion_name = _companion_collection_name(collection)
                if companion_name in document_store.client.list_collections():
                    document_store.delete_index(companion_name)
                    result["dropped_collection"] = companion_name
            # Preserve provenance and the durable deletion journal if native
            # cleanup returned without actually removing all caption vectors.
            index_name = create_safe_name(collection.id)
            native_exists = not is_lance_document_store(
                document_store
            ) or document_store.client.has_collection(index_name)
            if native_exists and has_caption_vectors(document_store, index_name):
                raise HTTPException(
                    status_code=409,
                    detail="Caption vector deletion is incomplete; retry before changing providers.",
                )
            locked.clear_embedding_provenance()
            locked.finish_delete()
            return DeleteCaptionEmbeddingsResponse(**result)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Collection caption deletion did not complete")
        raise HTTPException(
            status_code=503,
            detail="Caption deletion is incomplete. Retry deletion to finish cleanup.",
        ) from exc
    finally:
        _close_caption_fts_store(caption_store)
