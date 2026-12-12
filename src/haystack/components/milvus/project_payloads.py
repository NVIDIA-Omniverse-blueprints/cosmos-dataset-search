# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Large project records stored in a single atomic Milvus ARRAY row.

Legacy projects remain inline in the JSON registry until they grow beyond its
field limit. Publishing a small reference happens only after the payload row is
written. Once promoted, every update replaces that one payload row; shrinking a
project does not switch storage formats or expose stale inline data.
"""

import json
from uuid import uuid4

from pymilvus import DataType
from pymilvus.client.entity_helper import convert_to_json

from src.visual_search.exceptions import InputValidationError, ProjectPayloadReadError

PROJECT_PAYLOADS = "_project_payload_registry"
PAYLOAD_REFERENCE = "_cvds_project_payload"
CHUNK_BYTES = 60_000
# Keep a whole project comfortably below Milvus's 64 MiB RPC message ceiling.
MAX_PROJECT_BYTES = 16 * 1024 * 1024
MAX_CHUNKS = (MAX_PROJECT_BYTES + CHUNK_BYTES - 1) // CHUNK_BYTES


def _ensure_payload_registry(store):
    client = store.client
    if PROJECT_PAYLOADS in client.list_collections():
        return
    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=64)
    schema.add_field(
        "payload",
        DataType.ARRAY,
        element_type=DataType.VARCHAR,
        max_length=CHUNK_BYTES,
        max_capacity=MAX_CHUNKS,
    )
    schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=2)
    indexes = client.prepare_index_params()
    indexes.add_index(field_name="embedding", index_type="FLAT", metric_type="IP")
    client.create_collection(
        collection_name=PROJECT_PAYLOADS,
        schema=schema,
        index_params=indexes,
        consistency_level="Strong",
        using=client._using,
    )


def project_payload_id(record):
    """Resolve a captured reference without consulting a recreated registry row."""
    data = record["data"]
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except ValueError as exc:
            raise ProjectPayloadReadError(
                f"Invalid stored payload reference for {record['id']}"
            ) from exc
    if not isinstance(data, dict):
        raise ProjectPayloadReadError(
            f"Invalid stored payload reference for {record['id']}"
        )
    if PAYLOAD_REFERENCE not in data:
        return None
    project_id = record["id"]
    if data[PAYLOAD_REFERENCE] == 1:
        return project_id
    if data[PAYLOAD_REFERENCE] == 2:
        payload_id = data.get("payload_id")
        if isinstance(payload_id, str) and len(payload_id) == 32:
            if all(char in "0123456789abcdef" for char in payload_id):
                return payload_id
        raise ProjectPayloadReadError(
            f"Invalid stored payload reference for {project_id}"
        )
    raise ProjectPayloadReadError(
        f"Unsupported project payload version for {project_id}"
    )


def read_project_record(store, record):
    """Decode inline legacy data or the complete referenced payload, never part."""
    payload_id = project_payload_id(record)
    if payload_id is None:
        data = record["data"]
        payload = json.loads(data) if isinstance(data, str) else data
        if payload.get("id") != record["id"]:
            raise ProjectPayloadReadError(
                f"Invalid stored payload identity for {record['id']}"
            )
        return payload
    project_id = record["id"]
    if not store.client.has_collection(PROJECT_PAYLOADS):
        raise ProjectPayloadReadError(
            f"Missing stored payload for project {project_id}"
        )
    store.client.load_collection(PROJECT_PAYLOADS, using=store.client._using)
    rows = store.client.get(
        collection_name=PROJECT_PAYLOADS,
        ids=[payload_id],
        output_fields=["payload"],
        using=store.client._using,
    )
    if not rows:
        raise ProjectPayloadReadError(
            f"Missing stored payload for project {project_id}"
        )
    try:
        payload = json.loads("".join(rows[0]["payload"]))
        if not isinstance(payload, dict) or payload.get("id") != project_id:
            raise ValueError("Project payload identity does not match its registry")
    except (KeyError, TypeError, ValueError) as exc:
        raise ProjectPayloadReadError(
            f"Invalid stored payload for project {project_id}"
        ) from exc
    return payload


def write_project_record(
    store, registry, project_id, data, *, insert=False, payload_id=None
):
    """Publish a bounded inline record or atomically replace a large payload."""
    # ASCII escaping makes string length equal byte length, even for emoji/CJK.
    # Chunks are concatenated before decoding, so splitting an escape is safe.
    serialized = json.dumps(data, ensure_ascii=True, separators=(",", ":"))
    if len(serialized) > MAX_PROJECT_BYTES:
        raise InputValidationError(
            f"Project exceeds the {MAX_PROJECT_BYTES}-byte serialized size limit. "
            "Split saved documents across projects."
        )
    write = store.client.insert if insert else store.client.upsert
    # PyMilvus's JSON encoder escapes '/' unlike json.dumps. Check its actual
    # bytes before choosing the size-limited inline JSON field.
    if (
        payload_id is None
        and len(serialized) <= CHUNK_BYTES
        and len(convert_to_json(data)) <= CHUNK_BYTES
    ):
        write(
            collection_name=registry,
            data=[{"id": project_id, "embedding": [0, 0], "data": data}],
            using=store.client._using,
        )
        return

    _ensure_payload_registry(store)
    promoted = payload_id is not None
    # A standalone UUID fits the existing 64-byte primary-key field even when
    # the caller supplies a maximum-length custom project ID. Recreating that
    # ID must never reuse the payload targeted by an earlier delete request.
    payload_id = payload_id or uuid4().hex
    store.client.upsert(
        collection_name=PROJECT_PAYLOADS,
        data=[
            {
                "id": payload_id,
                "embedding": [0, 0],
                "payload": [
                    serialized[offset : offset + CHUNK_BYTES]
                    for offset in range(0, len(serialized), CHUNK_BYTES)
                ],
            }
        ],
        using=store.client._using,
    )
    if not promoted:
        # Never delete this payload on an ambiguous publication failure: the
        # server may have committed the reference before the connection failed.
        # Unpublished generations are retained; later attempts use fresh IDs.
        # The explicit maintenance reconciler removes them with writers paused.
        write(
            collection_name=registry,
            data=[
                {
                    "id": project_id,
                    "embedding": [0, 0],
                    "data": {PAYLOAD_REFERENCE: 2, "payload_id": payload_id},
                }
            ],
            using=store.client._using,
        )


def delete_project_payload(store, payload_id):
    """Remove only the payload captured before registry deletion."""
    if store.client.has_collection(PROJECT_PAYLOADS):
        store.client.delete(
            collection_name=PROJECT_PAYLOADS,
            ids=[payload_id],
            using=store.client._using,
        )
