# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded, partial-column cleanup for collection caption metadata."""

from pymilvus import DataType

from src.haystack.components.milvus.document_store import _expand_dynamic_meta
from src.visual_search.exceptions import InputValidationError

CAPTION_FIELDS = ("caption", "caption_model")


def clear_milvus_caption_metadata(document_store, collection_name):
    """Clear only caption fields; never read or rewrite visual embeddings."""
    client = document_store.client
    # Collection registration is lazy; an empty collection has no native table.
    # Backend/list failures still propagate, preserving the pending retry state.
    if collection_name not in client.list_collections():
        return 0
    description = client.describe_collection(collection_name=collection_name)
    fields = {field["name"]: field for field in description["fields"]}
    caption_fields = [
        name
        for name in CAPTION_FIELDS
        if name in fields or description.get("enable_dynamic_field", False)
    ]
    if not caption_fields:
        return 0
    replacements = {}
    for name in CAPTION_FIELDS:
        field = fields.get(name)
        if field is None or field.get("nullable"):
            replacements[name] = None
        elif field.get("type") == DataType.VARCHAR:
            replacements[name] = ""
        elif field.get("type") == DataType.JSON:
            replacements[name] = {}
        else:
            raise InputValidationError(
                f"Caption metadata field {name!r} has an unsupported schema."
            )

    count = 0
    iterator = client.query_iterator(
        collection_name=collection_name,
        filter="id != ''",
        output_fields=["id", *caption_fields],
        batch_size=500,
        consistency_level="Strong",
    )
    try:
        while batch := iterator.next():
            updates = []
            for source in batch:
                row = _expand_dynamic_meta(dict(source))
                changed = {
                    name: replacements[name]
                    for name in CAPTION_FIELDS
                    if row.get(name) not in (None, "", {})
                }
                if changed:
                    updates.append({"id": row["id"], **changed})
            if updates:
                result = client.upsert(
                    collection_name=collection_name,
                    data=updates,
                    partial_update=True,
                    timeout=30,
                )
                if result.get("upsert_count") != len(updates):
                    raise RuntimeError("Caption metadata cleanup was not acknowledged.")
                count += len(updates)
    finally:
        iterator.close()
    return count
