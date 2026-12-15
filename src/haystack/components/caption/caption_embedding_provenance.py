# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Service-owned caption embedding identity and serialized index access."""

import hashlib
import json
import os
from contextlib import contextmanager
from urllib.parse import urlsplit

import psycopg2

from src.haystack.components.vector_store import is_lance_document_store


class CaptionEmbeddingProvenanceError(ValueError):
    """Stored caption vectors cannot safely be used by this embedding client."""


class CaptionEmbeddingProvenanceUnavailableError(RuntimeError):
    """The durable provenance store cannot verify an index's identity."""


def embedding_provenance(client, document_store=None):
    """Identify the resolved embedding client, never caller-supplied caption labels."""
    provenance = {
        "provider": client.provider,
        "model": client.model,
        "embedding_dim": client.embedding_dim,
        **{
            key: getattr(client, key)
            for key in (
                "request_format",
                "embedding_type",
                "modality",
                "query_input_type",
                "passage_input_type",
                "query_prefix",
                "passage_prefix",
                "truncate",
            )
        },
    }
    if document_store is not None:
        backend = "lancedb" if is_lance_document_store(document_store) else "milvus"
        uri = str(getattr(document_store, "uri", ""))
        if "://" in uri:
            parsed = urlsplit(uri)
            # Credentials may rotate without changing the index identity.
            uri = f"{parsed.scheme}://{parsed.hostname}:{parsed.port}{parsed.path}"
        storage = [backend, uri, getattr(document_store, "database", None)]
        provenance["vector_store"] = hashlib.sha256(
            json.dumps(storage).encode("utf-8")
        ).hexdigest()
    return provenance


def require_embedding_provenance(scope, expected, *, has_embeddings, write=False):
    """Fail closed on legacy/mismatched vectors; bind only an empty index."""
    stored = scope.embedding_provenance()
    if stored == expected:
        return
    if write and not has_embeddings:
        # Commit the binding before any vector write. If that write partially
        # succeeds, retries still cannot mix a different model into the index.
        scope.bind_embedding_provenance(expected)
        return
    reason = (
        "has no verified embedding provenance"
        if stored is None
        else "was indexed with a different embedding provider, model, or contract"
    )
    raise CaptionEmbeddingProvenanceError(
        f"Caption index {reason}. Delete this collection's caption embeddings "
        "through DELETE /v1/collections/{collection_id}/caption-embeddings, "
        "then re-upload all captions using the selected embedding provider. "
        "Caption model_name/caption_model labels cannot establish provenance."
    )


def has_caption_vectors(document_store, collection_name):
    """Use current vector data, not eventually-consistent collection statistics."""
    if is_lance_document_store(document_store):
        return document_store.has_caption_embeddings(collection_name)
    companion = collection_name + "_caption_emb"
    if companion not in document_store.client.list_collections():
        return False
    # A persisted companion may be released after restart or memory eviction.
    # Milvus requires it loaded even for an exact, strongly consistent count.
    document_store.client.load_collection(collection_name=companion)
    counts = document_store.client.query(
        collection_name=companion,
        filter="",
        output_fields=["count(*)"],
        consistency_level="Strong",
    )
    return bool(counts[0]["count(*)"])


def get_caption_provenance_store():
    from src.haystack.components.caption.caption_fts_store import CaptionFTSStore

    db_url = os.getenv("CAPTION_PG_URL", "")
    if not db_url:
        raise CaptionEmbeddingProvenanceUnavailableError(
            "Caption embedding provenance is unavailable. Configure CAPTION_PG_URL."
        )
    return CaptionFTSStore(db_url)


@contextmanager
def caption_embedding_scope(collection_id, *, store=None, write=False):
    """Hold one collection's lifecycle lock through validation and vector access."""
    owns_store = store is None
    try:
        if store is None:
            store = get_caption_provenance_store()
        scope = store.for_collection(collection_id)
        with scope.mutation() if write else scope.reading() as locked:
            if locked.pending_delete() is not None:
                raise CaptionEmbeddingProvenanceError(
                    "Caption deletion is pending; finish deletion before using caption embeddings."
                )
            yield locked
    except psycopg2.Error as exc:
        raise CaptionEmbeddingProvenanceUnavailableError(
            "Caption embedding provenance is unavailable; retry when caption storage is healthy."
        ) from exc
    finally:
        if owns_store and store is not None:
            store.conn.close()
