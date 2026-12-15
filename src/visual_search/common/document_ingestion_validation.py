# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate caller-owned document inputs before fetching or replacing rows."""

import math

from fastapi import HTTPException

from src.haystack.components.vector_store import is_vector_document_store
from src.visual_search.common.models import DocumentUploadEmbedding
from src.visual_search.common.pipelines import get_document_stores


def validate_document_uploads(index_pipeline, index_name, documents):
    """Apply the selected pipeline media contract and native collection shape."""
    metadata = index_pipeline.metadata
    supported = (
        metadata.get("supported_mime_types") if isinstance(metadata, dict) else None
    )
    if supported is not None:
        if (
            not isinstance(supported, list)
            or not supported
            or not all(isinstance(item, str) for item in supported)
        ):
            raise RuntimeError(
                "Invalid supported_mime_types in index pipeline metadata"
            )
        for document in documents:
            # Precomputed vectors go directly to storage through IndexTypeRouter;
            # their MIME type describes the original asset, not a model input.
            if (
                not isinstance(document, DocumentUploadEmbedding)
                and document.mime_type.value not in supported
            ):
                raise HTTPException(
                    415,
                    "Document MIME type is not supported by this indexing pipeline. "
                    f"Supported media types: {', '.join(supported)}.",
                )

    embedded = [
        document
        for document in documents
        if isinstance(document, DocumentUploadEmbedding)
    ]
    if not embedded:
        return
    for store in get_document_stores(index_pipeline):
        if not is_vector_document_store(store):
            continue
        # The persisted schema is authoritative even if deployment defaults have
        # changed since collection creation. Do not map storage failures to 422.
        description = store.client.describe_collection(collection_name=index_name)
        dimensions = [
            field.get("params", {}).get("dim")
            for field in description["fields"]
            if field.get("name") == "embedding"
        ]
        if len(dimensions) != 1 or dimensions[0] is None:
            raise RuntimeError("Collection has no visual embedding dimension")
        dimension = int(dimensions[0])
        for document in embedded:
            if len(document.embedding) != dimension or not all(
                math.isfinite(value) for value in document.embedding
            ):
                raise HTTPException(
                    422, f"Document embedding must contain {dimension} finite numbers."
                )
