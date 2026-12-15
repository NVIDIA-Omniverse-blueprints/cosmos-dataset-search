# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate Parquet metadata patches and checkpoint backend-specific updates."""

from __future__ import annotations

import io
import json
import math
import os
import re
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pymilvus import DataType, MilvusException
from pymilvus.client.entity_helper import convert_to_json

from src.haystack.components.document_identity import UPLOAD_IDENTITY

MAX_UPLOAD_BYTES = 64 * 1024 * 1024
MAX_DECODED_BYTES = 256 * 1024 * 1024
MAX_BATCH_BYTES = 16 * 1024 * 1024
MAX_ROWS = 1_000_000
MAX_JSON_FIELD_BYTES = 65536
COLLECTION_GENERATION_ERROR = (
    "Target LanceDB collection was deleted/recreated or its generation is unknown; "
    "submit a new metadata update job."
)
PROTECTED_FIELDS = {
    UPLOAD_IDENTITY,
    "id",
    "embedding",
    "content",
    "blob",
    "score",
    "$meta",
    "mime_type",
    "indexed_at",
    "caption_score",
}
CONTROL_FIELDS = {"document_id", "collection_id", "schema_version"}
INTEGER_BITS = {
    DataType.INT8: 8,
    DataType.INT16: 16,
    DataType.INT32: 32,
    DataType.INT64: 64,
}


class MetadataValidationError(ValueError):
    """The artifact or target collection cannot support this metadata update."""


def _caption_store_identity(store):
    """Resolve the physical advisory-lock namespace without admin privileges."""
    with store.conn, store.conn.cursor() as cursor:
        cursor.execute(
            "SELECT inet_server_addr()::text, current_setting('port'), "
            "pg_postmaster_start_time(), "
            "(SELECT oid FROM pg_database WHERE datname = current_database()), "
            "'collection_caption_state'::regclass::oid"
        )
        return cursor.fetchone()


@contextmanager
def _caption_metadata_mutation(collection_id, columns):
    """Fence real metadata writes against caption deletion and publication.

    Recovery also reads identity aliases and source metadata, so every mutation
    shares all configured caption-store locks. Empty columns mean validation
    only. Without caption storage, ordinary visual metadata remains independent.
    """
    if not columns:
        yield
        return
    db_url = os.getenv("CAPTION_PG_URL", "")
    if {"caption", "caption_model"}.intersection(columns) and not db_url:
        raise MetadataValidationError(
            "Caption metadata updates require CAPTION_PG_URL; configure it and retry."
        )

    from src.haystack.components.caption.caption_fts_store import CaptionFTSStore
    from src.visual_search.common.pipelines import caption_storage_urls

    with ExitStack() as stack:
        snapshots = []
        identities = set()
        endpoints = {}
        # Keep the shared URL order used by upload/deletion paths, but resolve
        # aliases before taking any lock. Relation OIDs preserve distinct schemas.
        urls = caption_storage_urls()
        for db_url in urls:
            try:
                store = CaptionFTSStore(db_url)
                stack.callback(store.conn.close)
                identity = _caption_store_identity(store)
                if identity[0] is None and len(urls) > 1:
                    raise MetadataValidationError(
                        "Multiple caption stores require TCP server addresses; "
                        "configure TCP caption database URLs and retry."
                    )
                endpoint, fingerprint = identity[:2], identity[2:]
                if fingerprint in endpoints and endpoints[fingerprint] != endpoint:
                    raise MetadataValidationError(
                        "Caption database aliases use inconsistent server addresses; "
                        "configure one address per caption store and retry."
                    )
                endpoints[fingerprint] = endpoint
                if identity in identities:
                    continue
                identities.add(identity)
                scope = store.for_collection(collection_id)
                snapshots.append(
                    (scope, scope.delete_generation(), scope.pending_delete())
                )
            except MetadataValidationError:
                raise
            except Exception as exc:
                raise MetadataValidationError(
                    "Caption lifecycle store is unavailable; restore it and retry the metadata update."
                ) from exc

        # Snapshot every store before the first wait: a later store can complete
        # deletion while an earlier lock is blocked, leaving no pending journal.
        for scope, generation, pending_before_lock in snapshots:
            try:
                locked = stack.enter_context(scope.mutation())
                pending = pending_before_lock or locked.pending_delete()
                generation_changed = generation != locked.delete_generation()
            except Exception as exc:
                raise MetadataValidationError(
                    "Caption lifecycle store is unavailable; restore it and retry the metadata update."
                ) from exc
            if pending is not None:
                raise MetadataValidationError(
                    "Caption deletion is incomplete. Retry deletion before retrying this metadata update."
                )
            if generation_changed:
                raise MetadataValidationError(
                    "Caption state changed during deletion; explicitly retry this metadata update."
                )
        yield


def expanded_array_bytes(array: pa.Array) -> int:
    """Count decoded Arrow bytes without expanding repeated string values."""
    dtype = array.type
    if pa.types.is_dictionary(dtype):
        # Parquet's BYTE_ARRAY leaves are read as dictionaries, including leaves
        # inside lists/structs. Only gather integer lengths, never string values.
        lengths = pc.take(pc.binary_length(array.dictionary), array.indices)
        offsets = (
            8
            if (
                pa.types.is_large_string(dtype.value_type)
                or pa.types.is_large_binary(dtype.value_type)
            )
            else 4
        )
        # Dictionary decoding can allocate a validity bitmap even without nulls.
        validity = (array.offset % 8 + len(array) + 7) // 8
        return len(array) * offsets + validity + (pc.sum(lengths).as_py() or 0)
    if pa.types.is_struct(dtype):
        children = [array.field(i) for i in range(dtype.num_fields)]
    elif (
        pa.types.is_list(dtype)
        or pa.types.is_large_list(dtype)
        or pa.types.is_map(dtype)
    ):
        start = array.offsets[0].as_py()
        stop = array.offsets[-1].as_py()
        children = [array.values.slice(start, stop - start)]
    elif pa.types.is_fixed_size_list(dtype):
        children = [
            array.values.slice(
                array.offset * dtype.list_size, len(array) * dtype.list_size
            )
        ]
    else:
        return array.nbytes
    return array.nbytes + sum(
        expanded_array_bytes(child) - child.nbytes for child in children
    )


def sized_batches(
    parquet: pq.ParquetFile, batch_size: int
) -> Iterator[tuple[pa.RecordBatch, int]]:
    """Enforce the artifact limit on expanded values before Python conversion."""
    decoded = 0
    for batch in parquet.iter_batches(batch_size=batch_size):
        size = sum(expanded_array_bytes(column) for column in batch.columns)
        decoded += size
        if decoded > MAX_DECODED_BYTES:
            raise MetadataValidationError("Decoded Parquet exceeds 256 MiB.")
        yield batch, size


def open_parquet(data: bytes) -> pq.ParquetFile:
    """Check declared and expanded sizes without materializing Python rows."""
    if not data or len(data) > MAX_UPLOAD_BYTES:
        raise MetadataValidationError(
            "Upload must contain 1 byte to 64 MiB of Parquet data."
        )
    try:
        metadata = pq.read_metadata(io.BytesIO(data))
        # Keep variable-length values encoded until their expansion is bounded.
        # Top-level names alone miss strings nested in event lists and structs.
        dictionary_columns = [
            metadata.schema.column(i).path
            for i in range(len(metadata.schema))
            if metadata.schema.column(i).physical_type == "BYTE_ARRAY"
        ]
        parquet = pq.ParquetFile(
            io.BytesIO(data), metadata=metadata, read_dictionary=dictionary_columns
        )
        names = parquet.schema_arrow.names
        if len(names) != len(set(names)) or "document_id" not in names:
            raise MetadataValidationError(
                "Parquet requires unique columns including document_id."
            )
        if not set(names) - CONTROL_FIELDS:
            raise MetadataValidationError(
                "Parquet must contain at least one metadata column."
            )
        if not 0 < parquet.metadata.num_rows <= MAX_ROWS:
            raise MetadataValidationError(
                "Parquet must contain between 1 and 1000000 rows."
            )
        encoded = sum(
            parquet.metadata.row_group(i).total_byte_size
            for i in range(parquet.metadata.num_row_groups)
        )
        if encoded > MAX_DECODED_BYTES:
            raise MetadataValidationError("Decoded Parquet exceeds 256 MiB.")
        # Footer sizes count dictionary values only once. Scan bounded Arrow
        # batches and count every reference before accepting/persisting the job.
        for _ in sized_batches(parquet, 250):
            pass
        return parquet
    except MetadataValidationError:
        raise
    except Exception as exc:
        raise MetadataValidationError("Unable to read Parquet metadata.") from exc


def check_target(
    client: Any, collection_name: str, columns: list[str]
) -> dict[str, dict]:
    """Validate the target and return its fields for per-value preflight checks."""
    version = client.get_server_version(timeout=30)
    match = re.match(r"v?(\d+)\.(\d+)\.(\d+)", version)
    if not match or tuple(map(int, match.groups())) < (2, 6, 2):
        raise MetadataValidationError("Metadata updates require Milvus 2.6.2 or newer.")
    schema = client.describe_collection(collection_name=collection_name, timeout=30)
    fields = {field["name"]: field for field in schema["fields"]}
    primary = [name for name, field in fields.items() if field.get("is_primary")]
    if primary != ["id"] or schema.get("auto_id", False):
        raise MetadataValidationError(
            "Metadata updates require a collection with explicit id keys."
        )
    protected = PROTECTED_FIELDS | {
        name for name, field in fields.items() if int(field.get("type", 0)) >= 100
    }
    for function in schema.get("functions", []):
        protected.update(function.get("output_field_names", []))
    metadata = set(columns) - CONTROL_FIELDS
    if metadata & protected:
        raise MetadataValidationError(
            "Metadata updates cannot modify identity, content, vector, or internal response fields: "
            + ", ".join(sorted(metadata & protected))
        )
    if any(
        not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,254}", name) for name in metadata
    ):
        raise MetadataValidationError(
            "Metadata columns must be valid Milvus field names."
        )
    if not schema.get("enable_dynamic_field", False) and metadata - fields.keys():
        raise MetadataValidationError(
            "Unknown metadata columns with dynamic fields disabled."
        )
    return fields


def validate_json_size(value: Any, name: str) -> None:
    """Measure the exact UTF-8 JSON bytes emitted by the pinned Milvus SDK."""
    if len(convert_to_json(value)) > MAX_JSON_FIELD_BYTES:
        raise MetadataValidationError(
            f"Metadata field '{name}' exceeds the {MAX_JSON_FIELD_BYTES}-byte JSON limit."
        )


def validate_field_value(value: Any, field: dict) -> None:
    """Check a declared scalar or array value without coercion or writes."""
    name = field["name"]
    dtype = field["type"]
    params = field.get("params", {})
    if dtype == DataType.BOOL:
        valid = isinstance(value, bool)
    elif dtype in INTEGER_BITS:
        limit = 2 ** (INTEGER_BITS[dtype] - 1)
        valid = type(value) is int and -limit <= value < limit
    elif dtype in (DataType.FLOAT, DataType.DOUBLE):
        valid = type(value) in (int, float) and math.isfinite(value)
        if valid and dtype == DataType.FLOAT:
            valid = abs(value) <= 3.4028234663852886e38
    elif dtype == DataType.VARCHAR:
        valid = isinstance(value, str) and len(value.encode("utf-8")) <= int(
            params.get("max_length", 65535)
        )
    elif dtype == DataType.JSON:
        validate_json_size(value, name)
        return
    elif dtype == DataType.ARRAY:
        if not isinstance(value, list) or len(value) > int(
            params.get("max_capacity", 4096)
        ):
            raise MetadataValidationError(
                f"Metadata field '{name}' requires an array within max_capacity."
            )
        element_type = field.get("element_type")
        if element_type not in {
            DataType.BOOL,
            *INTEGER_BITS,
            DataType.FLOAT,
            DataType.DOUBLE,
            DataType.VARCHAR,
        }:
            raise MetadataValidationError(
                f"Metadata field '{name}' has an unsupported array element type."
            )
        element_field = {**field, "name": name + "[]", "type": element_type}
        for item in value:
            validate_field_value(item, element_field)
        return
    else:
        raise MetadataValidationError(
            f"Metadata field '{name}' has an unsupported Milvus type."
        )
    if not valid:
        raise MetadataValidationError(
            f"Metadata field '{name}' must satisfy its {DataType(dtype).name} "
            "type and limits."
        )


def batches(
    parquet: pq.ParquetFile, collection_id: str, batch_size: int
) -> Iterator[list[dict]]:
    """Yield JSON-compatible patches, omitting null cells and control columns."""
    for batch, size in sized_batches(parquet, batch_size):
        if size > MAX_BATCH_BYTES:
            raise MetadataValidationError(
                "Decoded Parquet batch exceeds 16 MiB; reduce batch_size or row size."
            )
        rows = []
        for value in batch.to_pylist():
            document_id = value.pop("document_id")
            if not isinstance(document_id, str) or not document_id.strip():
                raise MetadataValidationError(
                    "Every document_id must be a nonempty string."
                )
            target = value.pop("collection_id", None)
            if target not in (None, "", collection_id):
                raise MetadataValidationError(
                    "Artifact collection_id does not match the target."
                )
            if value.pop("schema_version", "1.0") not in (None, "1.0"):
                raise MetadataValidationError(
                    "Unsupported metadata artifact schema_version."
                )
            # Arrow nulls mean absent patches, never deletion of stored metadata.
            patch = {key: child for key, child in value.items() if child is not None}
            if not patch:
                raise MetadataValidationError(
                    "Every row must contain a non-null metadata update."
                )
            try:
                json.dumps(patch, allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise MetadataValidationError(
                    "Metadata values must be finite JSON-compatible data."
                ) from exc
            rows.append({"id": document_id, **patch})
        yield rows


def require_existing(
    client: Any, collection_name: str, rows: list[dict], fields: dict[str, dict]
) -> None:
    """Check target IDs and merged dynamic JSON, without fetching vectors."""
    ids = [row["id"] for row in rows]
    dynamic_updates = {
        row["id"]: {name: value for name, value in row.items() if name not in fields}
        for row in rows
    }
    read_dynamic = any(dynamic_updates.values())
    found = client.query(
        collection_name=collection_name,
        filter="id in " + json.dumps(ids),
        output_fields=["id", "$meta"] if read_dynamic else ["id"],
        consistency_level="Strong",
        timeout=30,
    )
    missing = set(ids) - {row["id"] for row in found}
    if missing:
        raise MetadataValidationError(
            f"{len(missing)} document IDs in this batch do not exist; no new documents are inserted."
        )
    for stored in found:
        patch = dynamic_updates[stored["id"]]
        if not patch:
            continue
        # The SDK normally expands $meta. Accept packed responses as well.
        dynamic = stored.get("$meta", {})
        if isinstance(dynamic, str):
            dynamic = json.loads(dynamic)
        if not isinstance(dynamic, dict):
            raise MetadataValidationError(
                "Stored dynamic metadata must be a JSON object."
            )
        merged = {
            **dynamic,
            **{
                name: value
                for name, value in stored.items()
                if name not in fields and name != "$meta"
            },
            **patch,
        }
        validate_json_size(merged, "$meta")


class MilvusMetadataTarget:
    def __init__(self, client, collection_name, columns):
        self.client = client
        self.collection_name = collection_name
        self.fields = check_target(client, collection_name, columns)

    def validate(self, rows):
        for row in rows:
            for name, value in row.items():
                if name in self.fields:
                    validate_field_value(value, self.fields[name])
        require_existing(self.client, self.collection_name, rows, self.fields)

    def apply(self, rows, progress):
        # Recheck before each write; preflight may have taken several minutes.
        require_existing(self.client, self.collection_name, rows, self.fields)
        groups: dict[tuple, list] = defaultdict(list)
        for row in rows:
            groups[tuple(sorted(row))].append(row)
        for group in groups.values():
            for attempt in range(3):
                try:
                    result = self.client.upsert(
                        collection_name=self.collection_name,
                        data=group,
                        partial_update=True,
                        timeout=30,
                    )
                    if result.get("upsert_count") != len(group):
                        raise RuntimeError(
                            "Milvus did not acknowledge every metadata update."
                        )
                    break
                except MilvusException as exc:
                    # Retry connectivity/timeouts only, not invalid data/schema.
                    if attempt == 2 or exc.code not in (1, 4, 14):
                        raise
                    progress(retry_increment=1)
                    time.sleep(0.5 * (2**attempt))


def apply_metadata_parquet(
    data: bytes,
    *,
    client: Any,
    collection_name: str,
    collection_id: str,
    backend: str = "milvus",
    collection_generation: str | None = None,
    batch_size: int = 250,
    completed_rows: int = 0,
    dry_run: bool = False,
    progress: Callable[..., None] = lambda **_: None,
) -> dict:
    """Preflight the entire artifact, then checkpoint each completed input batch.

    Updates replace supplied values (including whole event arrays). Replaying a
    batch after an ambiguous transport failure is idempotent. There is no global
    transaction: completed batches remain applied if a later batch fails.
    """
    if not 1 <= batch_size <= 1000:
        raise MetadataValidationError("batch_size must be between 1 and 1000.")
    parquet = open_parquet(data)
    total = parquet.metadata.num_rows
    if not 0 <= completed_rows <= total or (
        completed_rows != total and completed_rows % batch_size
    ):
        raise MetadataValidationError("Invalid completed-row checkpoint.")
    # Enter before target preflight and hold through publication. Capture the
    # durable generation before waiting so a completed delete also fences a
    # previously waiting writer. Dry runs retain no caption-store dependency.
    columns = [] if dry_run else parquet.schema_arrow.names
    with _caption_metadata_mutation(collection_id, columns):
        if backend == "lancedb":
            # Keep the optional Lance runtime out of Milvus-only workers.
            from .lancedb_metadata_updates import LanceMetadataTarget

            target = LanceMetadataTarget(
                client.store,
                collection_name,
                parquet.schema_arrow.names,
                collection_generation=collection_generation,
            )
        elif backend == "milvus":
            target = MilvusMetadataTarget(
                client, collection_name, parquet.schema_arrow.names
            )
        else:
            raise MetadataValidationError("Unsupported metadata update backend.")
        progress(status="validating", total_rows=total, validated_rows=0)
        seen: set[str] = set()
        for rows in batches(parquet, collection_id, batch_size):
            ids = [row["id"] for row in rows]
            if len(set(ids)) != len(ids) or seen.intersection(ids):
                raise MetadataValidationError(
                    "Duplicate document_id in metadata artifact."
                )
            target.validate(rows)
            seen.update(ids)
            progress(validated_rows=len(seen))
        if dry_run:
            return {"total_rows": total, "completed_rows": 0, "status": "succeeded"}
        progress(status="updating")
        offset = 0
        for rows in batches(parquet, collection_id, batch_size):
            offset += len(rows)
            if offset <= completed_rows:
                continue
            target.apply(rows, progress)
            progress(completed_rows=offset)
    return {"total_rows": total, "completed_rows": total, "status": "succeeded"}
