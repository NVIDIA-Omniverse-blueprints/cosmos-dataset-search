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
"""
Milvus‑backed Haystack document store with a universal metadata registry.

Key points
----------
* `_collection_registry` is a single Milvus collection that stores every
  `Collection` record (JSON blob) irrespective of pipeline.
* All CRUD helpers route through `using=self.client._using`, mirroring the
  pattern used by Milvus bulk‑insert utilities.
"""

from __future__ import annotations

import json as _json
import logging
import os
from functools import cached_property
from typing import Any, Dict, List, Optional, Union
from urllib.parse import urlsplit

import numpy as np
import requests
from pymilvus import (
    BulkInsertState,
    Collection,
    DataType,
    MilvusClient,
    MilvusException,
    connections,
    utility,
)
from pymilvus.client.types import LoadState

from haystack.dataclasses import Document
from haystack.document_stores.types import DuplicatePolicy
from src.haystack.components.caption.collection_lifecycle import (
    caption_collection_lifecycle,
)
from src.haystack.components.milvus.filter_utils import LogicalFilterClause
from src.haystack.components.milvus.import_visibility import ImportVisibility
from src.haystack.components.milvus.project_payloads import (
    ProjectPayloadReadError,
    delete_project_payload,
    project_payload_id,
    read_project_record,
    write_project_record,
)
from src.haystack.components.milvus.schema_utils import MetadataConfig, MetadataField
from src.haystack.serializer import SerializerMixin
from src.visual_search.exceptions import InputValidationError

logger = logging.getLogger(__name__)

ID_FIELD = "id"
VECTOR_FIELD = "embedding"
COLL_META = "_collection_registry"  # global—not pipeline‑scoped
PROJ_META = "_project_registry"  # global—project namespace registry
DATASET_META = "_dataset_registry"  # global—dataset storage config registry


def _expand_dynamic_meta(entity: Dict[str, Any]) -> Dict[str, Any]:
    """Unpack Milvus's dynamic ``$meta`` JSON column into flat entity keys.

    Milvus collections created with ``enable_dynamic_field=True`` and
    ``output_fields=["*"]`` return all dynamic (non-typed) fields packed
    as a single JSON string under the ``"$meta"`` key, NOT as expanded
    top-level keys. ``haystack.Document.from_dict`` puts every unknown
    top-level key into ``Document.meta`` verbatim, so without this
    expansion ``d.meta == {"$meta": "<json blob>"}`` and
    ``d.meta.get("clip_id")`` always returns ``None`` even though
    ``clip_id`` was set at index time.

    Downstream consumers that rely on flat meta access break silently:

    * ``CaptionFTSSearchComponent.run`` (the combined-search
      ``caption_filter`` step) intersects ``matching_ids`` against
      ``{d.id, d.meta.get("clip_id"), d.meta.get("source_id")}`` and
      drops every doc because the meta keys are ``None``.
    * The BM25-only caption-search fallback in ``visual_search/v1/apis/
      search.py`` filters by ``d.meta.get("caption")`` and likewise
      finds nothing.
    * Search responses surface ``metadata`` to the UI; without expansion
      the UI receives a single ``$meta`` JSON blob instead of structured
      keys (``clip_id``, ``filename``, ``caption``, ...).

    Behaviour:

    * Parse ``$meta`` if it is a JSON string; merge keys with
      ``setdefault`` so any typed-column value already on ``entity``
      always wins (typed fields are the source of truth).
    * Accept the rare dict-shaped ``$meta`` (some Milvus builds /
      pymilvus versions hand it back pre-parsed) by merging directly.
    * On any parse failure preserve the original ``$meta`` value so we
      never silently drop data.
    """
    meta_blob = entity.pop("$meta", None)
    if meta_blob is None:
        return entity
    if isinstance(meta_blob, dict):
        for k, v in meta_blob.items():
            entity.setdefault(k, v)
        return entity
    if isinstance(meta_blob, str):
        try:
            parsed = _json.loads(meta_blob)
        except (ValueError, TypeError):
            entity["$meta"] = meta_blob
            return entity
        if isinstance(parsed, dict):
            for k, v in parsed.items():
                entity.setdefault(k, v)
            return entity
        entity["$meta"] = meta_blob
        return entity
    # Unknown shape - keep verbatim under $meta so callers can still inspect.
    entity["$meta"] = meta_blob
    return entity


# --------------------------------------------------------------------------- #
# Universal registry helpers (internal)                                       #
# --------------------------------------------------------------------------- #
def _ensure_collection_meta_exists(store: "MilvusDocumentStore") -> None:
    logger.warning("Ensuring collection metadata registry exists in Milvus")
    client = store.client
    if COLL_META in client.list_collections():
        return

    schema = client.create_schema(auto_id=False, enable_dynamic_field=True)
    schema.add_field(ID_FIELD, DataType.VARCHAR, is_primary=True, max_length=64)
    schema.add_field("data", DataType.JSON)
    schema.add_field(VECTOR_FIELD, DataType.FLOAT_VECTOR, dim=2)

    client.create_collection(
        collection_name=COLL_META,
        schema=schema,
        consistency_level="Strong",
        using=client._using,
    )
    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name=VECTOR_FIELD,
        index_type="FLAT",
        metric_type=store.metric_type,  # Use store's metric_type for consistency
        index_name="dummy_flat",
    )
    client.create_index(
        collection_name=COLL_META,
        index_params=index_params,
        using=client._using,
    )
    client.load_collection(collection_name=COLL_META, using=store.client._using)


def _get_collection_meta_by_id(
    store: "MilvusDocumentStore", coll_ids: List[str], *, timeout: Optional[int] = None
) -> List[dict]:
    logger.warning("Fetching metadata for collections %s", coll_ids)
    store.client.load_collection(
        collection_name=COLL_META, using=store.client._using, timeout=timeout
    )
    logger.warning(
        "Collection should be loaded",
    )
    collections = store.client.get(
        collection_name=COLL_META,
        ids=coll_ids,
        using=store.client._using,
        timeout=timeout,
    )
    if len(collections) == 0:
        logger.warning("No metadata found for collections %s", coll_ids)
        return []
    if len(collections) > 1:
        result = [collection["data"] for collection in collections]
    elif isinstance(collections, dict) and "data" in collections:
        result = [collections["data"]]
    elif isinstance(collections, list) and len(collections) == 1:
        result = [collections[0]["data"]]
    else:
        result = [collections]
    return result


def _meta_insert(store: "MilvusDocumentStore", coll_id: str, data: dict):
    logger.warning("Inserting metadata for collection %s: %s", coll_id, data)
    store.client.insert(
        collection_name=COLL_META,
        data=[{"id": coll_id, "embedding": [0, 0], "data": data}],
        using=store.client._using,
    )


def _meta_delete(store: "MilvusDocumentStore", coll_id: str):
    if coll_id == COLL_META:
        raise ValueError("Cannot delete the metadata registry collection itself.")
    # Caption vectors are collection-owned. Remove them before the registry
    # entry so a failed cleanup remains retryable and reusing this ID cannot
    # resurrect captions from the deleted collection.
    companion = coll_id + "_caption_emb"
    if store.client.has_collection(companion) and store.owns_caption_companion(coll_id):
        store.client.drop_collection(collection_name=companion)
    # Keep registration until both physical drops finish: API creation must not
    # reuse this name while an older deletion can still drop its new table.
    store.client.drop_collection(collection_name=coll_id)
    store.client.delete(
        collection_name=COLL_META,
        filter=f"id == '{coll_id}'",
        using=store.client._using,
    )


# --------------------------------------------------------------------------- #
# Project registry helpers (internal)                                         #
# --------------------------------------------------------------------------- #
def _ensure_project_registry_exists(store: "MilvusDocumentStore") -> None:
    client = store.client
    if PROJ_META in client.list_collections():
        return

    schema = client.create_schema(auto_id=False, enable_dynamic_field=True)
    schema.add_field(ID_FIELD, DataType.VARCHAR, is_primary=True, max_length=64)
    schema.add_field("data", DataType.JSON)
    schema.add_field(VECTOR_FIELD, DataType.FLOAT_VECTOR, dim=2)

    client.create_collection(
        collection_name=PROJ_META,
        schema=schema,
        consistency_level="Strong",
        using=client._using,
    )
    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name=VECTOR_FIELD,
        index_type="FLAT",
        metric_type=store.metric_type,
        index_name="proj_dummy_flat",
    )
    client.create_index(
        collection_name=PROJ_META,
        index_params=index_params,
        using=client._using,
    )
    client.load_collection(collection_name=PROJ_META, using=store.client._using)


def _get_project_meta_by_id(
    store: "MilvusDocumentStore", proj_ids: List[str]
) -> List[dict]:
    store.client.load_collection(collection_name=PROJ_META, using=store.client._using)
    records = store.client.get(
        collection_name=PROJ_META, ids=proj_ids, using=store.client._using
    )
    if isinstance(records, dict):
        records = [records]
    return [read_project_record(store, record) for record in records]


def _project_meta_insert(store: "MilvusDocumentStore", proj_id: str, data: dict):
    write_project_record(store, PROJ_META, proj_id, data, insert=True)


def _project_meta_delete(store: "MilvusDocumentStore", proj_id: str):
    records = store.client.get(
        collection_name=PROJ_META, ids=[proj_id], using=store.client._using
    )
    if not records:
        raise KeyError("Project ID not found in metadata store")
    # Capture the old generation before releasing the custom ID for reuse.
    # The project-ID fallback also cleans up legacy version-1 orphan rows.
    payload_id = project_payload_id(records[0]) or proj_id
    store.client.delete(
        collection_name=PROJ_META,
        ids=[proj_id],
        using=store.client._using,
    )
    delete_project_payload(store, payload_id)


# --------------------------------------------------------------------------- #
# Dataset registry helpers (internal)                                         #
# --------------------------------------------------------------------------- #
def _ensure_dataset_registry_exists(store: "MilvusDocumentStore") -> None:
    client = store.client
    if DATASET_META in client.list_collections():
        return

    schema = client.create_schema(auto_id=False, enable_dynamic_field=True)
    schema.add_field(ID_FIELD, DataType.VARCHAR, is_primary=True, max_length=64)
    schema.add_field("data", DataType.JSON)
    schema.add_field(VECTOR_FIELD, DataType.FLOAT_VECTOR, dim=2)

    client.create_collection(
        collection_name=DATASET_META,
        schema=schema,
        consistency_level="Strong",
        using=client._using,
    )
    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name=VECTOR_FIELD,
        index_type="FLAT",
        metric_type=store.metric_type,
        index_name="dataset_dummy_flat",
    )
    client.create_index(
        collection_name=DATASET_META,
        index_params=index_params,
        using=client._using,
    )
    client.load_collection(collection_name=DATASET_META, using=store.client._using)


def _get_dataset_meta_by_id(
    store: "MilvusDocumentStore", dataset_ids: List[str]
) -> List[dict]:
    store.client.load_collection(
        collection_name=DATASET_META, using=store.client._using
    )
    records = store.client.get(
        collection_name=DATASET_META, ids=dataset_ids, using=store.client._using
    )
    if not records:
        return []
    if len(records) > 1:
        return [r["data"] for r in records]
    elif isinstance(records, dict) and "data" in records:
        return [records["data"]]
    elif isinstance(records, list) and len(records) == 1:
        return [records[0]["data"]]
    return [records]


def _dataset_meta_insert(store: "MilvusDocumentStore", dataset_id: str, data: dict):
    store.client.insert(
        collection_name=DATASET_META,
        data=[{"id": dataset_id, "embedding": [0, 0], "data": data}],
        using=store.client._using,
    )


def _dataset_meta_delete(store: "MilvusDocumentStore", dataset_id: str):
    records = store.client.get(
        collection_name=DATASET_META,
        ids=[dataset_id],
        output_fields=[ID_FIELD],
        using=store.client._using,
    )
    if not records:
        raise KeyError("Dataset ID not found in metadata store")
    store.client.delete(
        collection_name=DATASET_META,
        ids=[dataset_id],
        using=store.client._using,
    )


# --------------------------------------------------------------------------- #
# Main store                                                                   #
# --------------------------------------------------------------------------- #
class MilvusDocumentStore(SerializerMixin):
    def __init__(
        self,
        uri: str,
        *,
        api_key: Optional[str] = None,
        database: Optional[str] = None,
        embedding_dim: int = 768,
        similarity: str = "dot_product",
    ):
        """
        Initialize a MilvusDocumentStore instance.

        Args:
            uri: The connection URI for the Milvus instance.
            api_key: Optional API key for authentication.
            database: Optional database name to connect to.
            embedding_dim: Dimension of the embedding vectors (default: 768).
            similarity: Similarity metric to use. Options: "dot_product", "cosine", "l2", "euclidean" (default: "dot_product").
        """
        self.uri = uri
        self.api_key = api_key
        self.database = database
        self.embedding_dim = embedding_dim

        self.similarity = similarity
        self.metric_type = (
            "COSINE"
            if similarity == "cosine"
            else "L2" if similarity in ("l2", "euclidean") else "IP"
        )
        self.dummy_data = [0] * embedding_dim

        conn: dict[str, Union[str, bool, None]] = {
            "uri": uri,
            "user": os.getenv("MILVUS_USERNAME"),
            "password": os.getenv("MILVUS_PASSWORD"),
            "db_name": database,
        }
        if os.getenv("MILVUS_CERTS_PATH"):
            p = os.getenv("MILVUS_CERTS_PATH")
            conn.update(
                secure=True,
                client_pem_path=f"{p}/client.pem",
                client_key_path=f"{p}/client.key",
                ca_pem_path=f"{p}/ca.pem",
                server_name=os.getenv("MILVUS_SERVER"),
            )
        if api_key:
            conn["token"] = api_key

        logger.warning(
            "Connecting to Milvus at %s with database %s",
            uri,
            database,
        )
        self.client = MilvusClient(**conn)  # type: ignore
        logger.warning(
            "Connected to Milvus at %s with database %s",
            uri,
            database,
        )

        logger.warning(
            "Calling _ensure_collection_meta_exists to initialize metadata registry"
        )
        _ensure_collection_meta_exists(self)
        logger.warning("Metadata registry initialized successfully")

    @property
    def using_alias(self) -> str:
        """Return the pymilvus connection alias used by this document store."""
        return self.client._using

    # ---------------------------------------------------------------
    # Standard doc‑level operations
    # ---------------------------------------------------------------
    def write_documents(
        self,
        collection_name: str,
        documents: List[Document],
        policy: Optional[DuplicatePolicy] = DuplicatePolicy.NONE,
    ) -> int:
        """
        Write documents to a Milvus collection.

        Args:
            collection_name: Name of the collection to write documents to.
            documents: List of Document objects to write.
            policy: Policy for handling duplicate documents (currently not implemented).

        Returns:
            Number of documents successfully inserted.
        """
        logger.warning(
            "Writing %d documents to collection %s with policy %s",
            len(documents),
            collection_name,
            policy,
        )
        if not documents:
            return 0

        docs_modified = []
        for doc in documents:
            embedding = doc.embedding if doc.embedding is not None else self.dummy_data
            if embedding is not None and hasattr(embedding, "__len__"):
                embedding = np.array(embedding, dtype=np.float32)
                embedding = embedding / np.linalg.norm(embedding)
                embedding = embedding.tolist()

            doc_dict = {
                ID_FIELD: doc.id,
                VECTOR_FIELD: embedding,
            }
            if doc.content is not None:
                doc_dict["content"] = doc.content
            for k, v in doc.meta.items():
                if v is not None:
                    doc_dict[k] = v
            docs_modified.append(doc_dict)

        collection = Collection(name=collection_name, using=self.client._using)
        # Note: We use insert here instead of upsert for performance reasons with large datasets.
        # The API already handles deduplication by deleting before inserting, so insert is sufficient.
        logger.debug(
            "Inserting %d docs into collection %s", len(docs_modified), collection_name
        )
        res = collection.insert(
            data=docs_modified,
        )
        logger.debug(
            "Inserted %d docs into collection %s", res.insert_count, collection_name
        )
        return res.insert_count

    def filter_documents(
        self,
        collection_name: str,
        filters: Optional[Union[Dict[str, Any], str]] = None,
        return_embedding: bool = False,
        output_fields: Optional[List[str]] = None,
        *,
        use_json_stats: Optional[bool] = None,
        consistency_level: Optional[str] = None,
    ) -> List[Document]:
        """
        Filter and retrieve documents from a collection based on metadata filters.

        Args:
            collection_name: Name of the collection to search in.
            filters: Either a Milvus filter string or a dictionary of filters to apply.
            return_embedding: Whether to include embeddings in the returned documents.
            use_json_stats: Optional native query-plan override. Caption identity
                reads disable JSON statistics to avoid string-IN false negatives
                in Milvus 2.6.4 (upstream fix #45956, included in 2.6.7).
                None preserves the server default for other filter workloads.
            consistency_level: Optional query/get consistency override. Ingestion
                validation uses Strong to observe acknowledged visual writes.
                None preserves the collection default.
            output_fields: Optional Milvus output fields to retrieve.

        Returns:
            List of Document objects matching the filters.

        Raises:
            InputValidationError: If no filters are provided.
        """
        if not filters:
            raise InputValidationError(
                "Empty filter is not supported for performance reasons."
            )

        if isinstance(filters, str):
            milvus_filter = filters
        else:
            milvus_filter = LogicalFilterClause.parse(filters).convert_to_milvus()

        query_options = (
            {"filter_params": {"expr_use_json_stats": use_json_stats}}
            if use_json_stats is not None
            else {}
        )
        consistency_options = (
            {"consistency_level": consistency_level}
            if consistency_level is not None
            else {}
        )
        query_options.update(consistency_options)
        selected_output_fields = output_fields or ["*"]

        if return_embedding:
            ids = [
                x[ID_FIELD]
                for x in self.client.query(
                    collection_name=collection_name,
                    filter=milvus_filter,
                    output_fields=[ID_FIELD],
                    using=self.client._using,
                    **query_options,
                )
            ]
            res = self.client.get(
                collection_name=collection_name,
                ids=ids,
                output_fields=list(
                    dict.fromkeys([*selected_output_fields, VECTOR_FIELD])
                ),
                using=self.client._using,
                **consistency_options,
            )
            res_docs = []
            for hit in res:
                embed = hit.pop(VECTOR_FIELD, None)
                hit = _expand_dynamic_meta(hit)
                doc = Document.from_dict(hit)
                doc.embedding = embed
                res_docs.append(doc)
            return res_docs

        res = self.client.query(
            collection_name=collection_name,
            filter=milvus_filter,
            output_fields=selected_output_fields,
            using=self.client._using,
            **query_options,
        )
        res_docs = []
        for hit in res:
            hit.pop(VECTOR_FIELD, None)
            hit = _expand_dynamic_meta(hit)
            res_docs.append(Document.from_dict(hit))
        return res_docs

    # ---------------------------------------------------------------
    # Search helpers
    # ---------------------------------------------------------------
    def get_embedding_count(self, collection_name: str) -> int:
        """
        Get the total number of embeddings in a collection.

        Args:
            collection_name: Name of the collection.

        Returns:
            Live embeddings when loaded; otherwise the statistics count, which
            may include superseded upsert versions until compaction.
        """
        unloaded = {LoadState.NotLoad, LoadState.Loading}
        state = self.client.get_load_state(collection_name=collection_name, timeout=30)[
            "state"
        ]
        if state not in unloaded:
            try:
                result = self.client.query(
                    collection_name=collection_name,
                    filter="",
                    output_fields=["count(*)"],
                    consistency_level="Strong",
                    timeout=30,
                )
                return int(result[0]["count(*)"])
            except MilvusException:
                # A collection can be released between the state check and query.
                state = self.client.get_load_state(
                    collection_name=collection_name, timeout=30
                )["state"]
                if state not in unloaded:
                    raise
        # Preserve the former statistics-based count for unloaded collections.
        # It can include superseded versions until compaction; do not load a
        # collection just to display its information.
        stats = self.client.get_collection_stats(
            collection_name=collection_name, timeout=30
        )
        return int(stats["row_count"])

    def get_existing_ids(
        self,
        collection_name: str,
        ids: List,
        timeout: Optional[float] = None,
        *,
        consistency_level: Optional[str] = None,
    ) -> List:
        """
        Check which of the provided IDs exist in the collection.

        Args:
            collection_name: Name of the collection to check.
            ids: List of document IDs to check for existence.
            timeout: Optional timeout for the operation.
            consistency_level: Optional read consistency for ingestion preflight.
                None preserves the collection default.

        Returns:
            List of IDs that exist in the collection.
        """
        options = (
            {"consistency_level": consistency_level}
            if consistency_level is not None
            else {}
        )
        res = self.client.get(
            collection_name=collection_name,
            ids=ids,
            output_fields=[ID_FIELD],
            timeout=timeout,
            using=self.client._using,
            **options,
        )
        return [x[ID_FIELD] for x in res]

    def _embedding_retrieval(
        self,
        collection_name: str,
        query_embedding: np.ndarray,
        filters: Optional[Union[Dict[str, Any], str]] = None,
        top_k: int = 10,
        search_params: Dict = {},
        return_embedding: Optional[bool] = None,
    ) -> List[Document]:
        if len(query_embedding) != self.embedding_dim:
            raise InputValidationError(
                f"Embedding dimension {len(query_embedding)} does not match expected {self.embedding_dim}."
            )

        load_state = self.client.get_load_state(collection_name=collection_name)
        if load_state.get("state") != LoadState.Loaded:
            raise InputValidationError(f"Collection {collection_name} is not loaded.")

        milvus_filter = None
        if filters:
            milvus_filter = (
                filters
                if isinstance(filters, str)
                else LogicalFilterClause.parse(filters).convert_to_milvus()
            )

        if "nprobe" not in search_params:
            search_params["nprobe"] = 32

        # Required for GPU_CAGRA with adapt_for_cpu=true; harmless for other index types.
        # Without ef, the Knowhere CPU-adapted CAGRA search path hits a bad optional access.
        if "ef" not in search_params:
            search_params["ef"] = 64

        group_by_field = search_params.get("group_by_field")
        res = self.client.search(
            collection_name=collection_name,
            data=[query_embedding],
            filter=milvus_filter,
            output_fields=["*"],
            group_by_field=group_by_field,
            search_params={"metric_type": self.metric_type, "params": search_params},
            limit=top_k,
            using=self.client._using,
        )
        if not res:
            return []

        res = res[0]
        res_vectors = {}
        if return_embedding:
            ids = [x["entity"]["id"] for x in res]
            vecs = self.client.get(
                collection_name=collection_name,
                ids=ids,
                output_fields=[VECTOR_FIELD],
                using=self.client._using,
            )
            res_vectors = {val[ID_FIELD]: val[VECTOR_FIELD] for val in vecs}

        docs = []
        for hit in res:
            # Expand $meta JSON before from_dict so dynamic fields (clip_id,
            # caption, source_id, ...) end up as flat keys on Document.meta
            # instead of buried inside an opaque "$meta" string. See
            # _expand_dynamic_meta for the gory details and why this matters
            # for caption_filter / BM25-fallback paths.
            entity = _expand_dynamic_meta(hit["entity"])
            doc = Document.from_dict(entity)
            doc.score = hit["distance"]
            doc.embedding = res_vectors.get(hit[ID_FIELD]) if return_embedding else None
            docs.append(doc)
        return docs

    # ---------------------------------------------------------------
    # Deletion helpers
    # ---------------------------------------------------------------
    def delete_documents(self, collection_name: str, document_ids: List[str]) -> None:
        """
        Delete documents from a collection by their IDs.

        Args:
            collection_name: Name of the collection.
            document_ids: List of document IDs to delete.
        """
        self.client.delete(
            collection_name=collection_name,
            pks=document_ids,
            using=self.client._using,
        )

    def delete_documents_by_filter(
        self,
        collection_name: str,
        filters: Optional[Union[Dict[str, Any], str]] = None,
    ) -> int:
        """
        Delete documents from a collection based on metadata filters.

        Args:
            collection_name: Name of the collection.
            filters: Either a Milvus filter string or a dictionary of filters to apply.

        Returns:
            Number of documents deleted.

        Raises:
            InputValidationError: If no filters are provided.
        """
        if not filters:
            raise InputValidationError(
                "Empty filter is not supported for performance reasons."
            )

        milvus_filter = (
            filters
            if isinstance(filters, str)
            else LogicalFilterClause.parse(filters).convert_to_milvus()
        )
        res = self.client.delete(
            collection_name=collection_name,
            filter=milvus_filter,
            using=self.client._using,
        )
        return res.get("delete_count", 0)

    def delete_index(self, index: str) -> None:
        """
        Drop (delete) a Milvus collection.

        Args:
            index: Name of the collection to drop.
        """
        self.client.drop_collection(index, using=self.client._using)

    # ---------------------------------------------------------------
    # Collection creation
    # ---------------------------------------------------------------
    def create_index(
        self,
        index: str,
        collection_config: Dict = {},
        index_config: Dict = {},
        metadata_config: MetadataConfig = MetadataConfig(),
    ) -> None:
        """
        Create a new Milvus collection with specified configuration.

        Args:
            index: Name of the collection to create.
            collection_config: Milvus collection configuration parameters.
            index_config: Vector index configuration parameters.
            metadata_config: Configuration for metadata fields including schema definition.
        """
        logger.warning(
            "Creating collection %s with config: %s, index config: %s, metadata config: %s",
            index,
            collection_config,
            index_config,
            metadata_config,
        )
        if index in self.client.list_collections():
            return

        # build schema
        schema = MilvusClient.create_schema(
            auto_id=False, enable_dynamic_field=metadata_config.allow_dynamic_schema
        )
        schema.add_field(ID_FIELD, DataType.VARCHAR, is_primary=True, max_length=255)
        schema.add_field(VECTOR_FIELD, DataType.FLOAT_VECTOR, dim=self.embedding_dim)

        for field in metadata_config.fields:
            params = {}
            if field.max_length:
                params["max_length"] = field.max_length
            if field.max_capacity:
                params["max_capacity"] = field.max_capacity
            if field.element_dtype:
                params["element_type"] = DataType[field.element_dtype.value]

            schema.add_field(
                field_name=field.name,
                datatype=DataType[field.dtype.value],
                is_partition_key=field.is_partition_key,
                **params,
            )
        logger.warning("Creating a collection using the following configuration:")
        logger.warning("Name: %s", index)
        logger.warning("Schema: %s", schema)
        logger.warning("Collection config: %s", collection_config)
        self.client.create_collection(
            collection_name=index,
            schema=schema,
            using=self.client._using,
            **collection_config,
        )

        index_config["metric_type"] = self.metric_type
        index_params = self.client.prepare_index_params()
        index_params.add_index(field_name=VECTOR_FIELD, **index_config)
        logger.warning("Creating index:")
        logger.warning("Parameters: %s", index_params)
        self.client.create_index(
            collection_name=index,
            index_params=index_params,
            using=self.client._using,
        )
        self.client.load_collection(collection_name=index, using=self.client._using)

    # ---------------------------------------------------------------
    # Metadata‑registry CRUD (universal across pipelines)
    # ---------------------------------------------------------------
    def register_collection(self, collection_id: str, data: dict) -> None:
        """
        Insert a new collection metadata entry. Raises ValueError if id exists.
        """
        _ensure_collection_meta_exists(self)
        if _get_collection_meta_by_id(self, [collection_id]):
            raise ValueError("Collection ID already registered")
        _meta_insert(self, collection_id, data)

    def update_collection_meta(self, collection_id: str, updates: dict) -> None:
        """
        Patch an existing collection metadata entry.
        """
        _ensure_collection_meta_exists(self)
        record = _get_collection_meta_by_id(self, [collection_id])
        if not record:
            raise KeyError("Collection ID not found in metadata store")
        raw = record[0]
        if isinstance(raw, str):
            raw = _json.loads(raw)
        raw.update(updates)

        # Use Milvus native upsert (available since 2.3+) instead of manual delete-then-insert
        # This is more efficient and cleaner than our previous approach
        logger.warning("Upserting metadata for collection %s: %s", collection_id, raw)
        self.client.upsert(
            collection_name=COLL_META,
            data=[{"id": collection_id, "embedding": [0, 0], "data": raw}],
            using=self.client._using,
        )

    def fetch_collection_meta(
        self, collection_ids: List[str], *, timeout: Optional[int] = None
    ) -> List[dict]:
        """
        Return collection metadata list, or empty list if not present.
        """
        if timeout is None:
            _ensure_collection_meta_exists(self)
        elif not self.client.has_collection(COLL_META, timeout=timeout):
            # Bounded admission checks are read-only; registry creation belongs
            # to collection provisioning, outside this request's time budget.
            return []
        record = _get_collection_meta_by_id(self, collection_ids, timeout=timeout)
        if len(record) == 0:
            return []
        if isinstance(record, str):
            record = _json.loads(record)
        return record

    def owns_caption_companion(self, collection_id: str) -> bool:
        """Recognize explicit ownership or the exact unregistered legacy schema."""
        companion = collection_id + "_caption_emb"
        if self.fetch_collection_meta([companion]):
            return False
        description = self.client.describe_collection(companion)
        owner = description.get("description", "")
        if owner and owner != "cvds:caption-owner:" + collection_id:
            return False
        fields = {field["name"]: field for field in description.get("fields", [])}
        expected = {
            "id": DataType.VARCHAR,
            "embedding": DataType.FLOAT_VECTOR,
            "clip_id": DataType.VARCHAR,
            "model_name": DataType.VARCHAR,
            "data_source": DataType.VARCHAR,
        }
        return (
            set(fields) == set(expected)
            and not description.get("enable_dynamic_field", False)
            and fields["id"].get("is_primary", False)
            and not description.get("auto_id", False)
            and all(
                fields[name].get("type") == dtype for name, dtype in expected.items()
            )
        )

    def caption_collection_token(self, collection_id: str):
        """Native incarnation, used to reject an upload queued across recreation."""
        return self.client.describe_collection(collection_id)["collection_id"]

    def delete_collection(self, collection_id: str) -> None:
        """
        Remove collection metadata entry (no error if missing).
        """
        _ensure_collection_meta_exists(self)
        try:
            token = (
                self.caption_collection_token(collection_id)
                if self.client.has_collection(collection_id)
                else None
            )
            # An earlier deletion may have removed the base but failed before
            # registry cleanup. Such retries still must not touch a replacement.
            metadata = (
                self.fetch_collection_meta([collection_id]) if token is None else None
            )
            with caption_collection_lifecycle(collection_id):
                current = (
                    self.caption_collection_token(collection_id)
                    if self.client.has_collection(collection_id)
                    else None
                )
                if current != token or (
                    token is None
                    and self.fetch_collection_meta([collection_id]) != metadata
                ):
                    raise ValueError(
                        "Collection incarnation changed while deletion was waiting"
                    )
                _meta_delete(self, collection_id)
        except Exception:
            raise KeyError("Collection ID not found in metadata store")

    # ---------------------------------------------------------------
    # Project‑registry CRUD
    # ---------------------------------------------------------------
    def register_project(self, project_id: str, data: dict) -> None:
        """Insert a new project metadata entry. Raises ValueError if id exists."""
        _ensure_project_registry_exists(self)
        if _get_project_meta_by_id(self, [project_id]):
            raise ValueError("Project ID already registered")
        _project_meta_insert(self, project_id, data)

    def fetch_project_meta(self, project_ids: List[str]) -> List[dict]:
        """Return project metadata list, or empty list if not present."""
        _ensure_project_registry_exists(self)
        return _get_project_meta_by_id(self, project_ids)

    def list_all_projects(self, *, errors: Optional[List[dict]] = None) -> List[dict]:
        """Return inline and large projects stored in the project registry."""
        _ensure_project_registry_exists(self)
        self.client.load_collection(collection_name=PROJ_META, using=self.client._using)
        records = self.client.query(
            collection_name=PROJ_META,
            filter="id != ''",
            output_fields=["id", "data"],
            using=self.client._using,
        )
        projects = []
        for record in records:
            try:
                projects.append(read_project_record(self, record))
            except ProjectPayloadReadError as exc:
                if errors is None:
                    raise
                errors.append(
                    {
                        "project_id": record["id"],
                        "code": "project_payload_unavailable",
                        "message": str(exc),
                    }
                )
        return projects

    def update_project_meta(self, project_id: str, updates: dict) -> None:
        """Patch an existing project, preserving its storage format after promotion."""
        _ensure_project_registry_exists(self)
        records = self.client.get(
            collection_name=PROJ_META, ids=[project_id], using=self.client._using
        )
        if not records:
            raise KeyError("Project ID not found in metadata store")
        record = records[0]
        raw = read_project_record(self, record)
        raw.update(updates)
        write_project_record(
            self,
            PROJ_META,
            project_id,
            raw,
            payload_id=project_payload_id(record),
        )

    def delete_project_meta(self, project_id: str) -> None:
        """Remove a project metadata entry."""
        _ensure_project_registry_exists(self)
        _project_meta_delete(self, project_id)

    # ---------------------------------------------------------------
    # Dataset‑registry CRUD
    # ---------------------------------------------------------------
    def register_dataset(self, dataset_id: str, data: dict) -> None:
        """Insert a new dataset metadata entry. Raises ValueError if id exists."""
        _ensure_dataset_registry_exists(self)
        if _get_dataset_meta_by_id(self, [dataset_id]):
            raise ValueError("Dataset ID already registered")
        _dataset_meta_insert(self, dataset_id, data)

    def fetch_dataset_meta(self, dataset_ids: List[str]) -> List[dict]:
        """Return dataset metadata list, or empty list if not present."""
        _ensure_dataset_registry_exists(self)
        return _get_dataset_meta_by_id(self, dataset_ids)

    def list_all_datasets(self) -> List[dict]:
        """Return all datasets stored in the dataset registry."""
        _ensure_dataset_registry_exists(self)
        self.client.load_collection(
            collection_name=DATASET_META, using=self.client._using
        )
        records = self.client.query(
            collection_name=DATASET_META,
            filter="id != ''",
            output_fields=["id", "data"],
            using=self.client._using,
        )
        return [r["data"] for r in records if "data" in r]

    def update_dataset_meta(self, dataset_id: str, updates: dict) -> None:
        """Patch an existing dataset metadata entry."""
        _ensure_dataset_registry_exists(self)
        record = _get_dataset_meta_by_id(self, [dataset_id])
        if not record:
            raise KeyError("Dataset ID not found in metadata store")
        raw = record[0]
        if isinstance(raw, str):
            raw = _json.loads(raw)
        raw.update(updates)
        self.client.upsert(
            collection_name=DATASET_META,
            data=[{"id": dataset_id, "embedding": [0, 0], "data": raw}],
            using=self.client._using,
        )

    def delete_dataset_meta(self, dataset_id: str) -> None:
        """Remove a dataset metadata entry."""
        _ensure_dataset_registry_exists(self)
        _dataset_meta_delete(self, dataset_id)

    def copy_documents_between_collections(
        self,
        source_collection_name: str,
        target_collection_name: str,
        filters: Optional[str] = None,
        batch_size: int = 500,
    ) -> int:
        """
        Copy all documents (including embeddings) from source to target collection.

        Args:
            source_collection_name: Milvus collection to read from.
            target_collection_name: Milvus collection to write into.
            filters: Optional Milvus filter expression; defaults to all documents.
            batch_size: Number of IDs to fetch per batch.

        Returns:
            Total number of documents copied.
        """
        filter_expr = filters if filters else "id != ''"

        # Collect all document IDs from the source collection
        all_ids = [
            x[ID_FIELD]
            for x in self.client.query(
                collection_name=source_collection_name,
                filter=filter_expr,
                output_fields=[ID_FIELD],
                using=self.client._using,
            )
        ]

        if not all_ids:
            return 0

        total_copied = 0
        target_collection = Collection(
            name=target_collection_name, using=self.client._using
        )

        for i in range(0, len(all_ids), batch_size):
            batch_ids = all_ids[i : i + batch_size]
            docs = self.client.get(
                collection_name=source_collection_name,
                ids=batch_ids,
                output_fields=["*"],
                using=self.client._using,
            )
            if not docs:
                continue
            # Ensure embedding field is present; use dummy if missing
            for doc in docs:
                if VECTOR_FIELD not in doc or doc[VECTOR_FIELD] is None:
                    doc[VECTOR_FIELD] = self.dummy_data
            res = target_collection.insert(data=docs)
            total_copied += res.insert_count

        return total_copied

    # ---------------------------------------------------------------
    # Bulk‑insert helpers (unchanged except for alias usage)
    # ---------------------------------------------------------------
    def bulk_insert_files(
        self,
        collection_name: str,
        file_paths: List[str],
        **storage_opts,
    ) -> List[int]:
        """
        Perform bulk insert of files into a Milvus collection.

        Args:
            collection_name: Name of the collection to insert into.
            file_paths: List of file paths to insert (typically Parquet files).
            **storage_opts: Additional storage options passed to Milvus bulk insert.

        Returns:
            List of job IDs for the bulk insert operations.
        """
        return utility.do_bulk_insert(
            collection_name=collection_name,
            files=file_paths,
            using=self.client._using,
            **storage_opts,
        )

    @cached_property
    def _bulk_import_visibility(self):
        return ImportVisibility(self.client)

    def get_bulk_insert_state(self, job_id: int):
        """
        Get the status of a bulk insert job.

        Args:
            job_id: The job ID returned from bulk_insert_files.

        Returns:
            Bulk insert job state object containing status information.
        """
        # PyMilvus 2.6.2 requires an int to bound its retry budget as well
        # as the individual RPC deadline; a float keeps the default 75 retries.
        state = utility.get_bulk_insert_state(
            job_id, using=self.client._using, timeout=5
        )
        if state.state == BulkInsertState.ImportCompleted and not state.collection_name:
            # Milvus 2.6's legacy gRPC response omits collection metadata. The
            # v2 job description remains authoritative across worker restarts.
            record = self._import_job_request("describe", {"jobId": str(job_id)})
            collection = record.get("collectionName")
            if not isinstance(collection, str) or not collection:
                raise MilvusException(message="Import job collection is unavailable")
            state.infos[BulkInsertState.IMPORT_COLLECTION] = collection
        return self._bulk_import_visibility.confirm([state])[0]

    def _import_job_request(self, action, payload):
        """Use the same database, authentication and TLS as the document store."""
        uri = self.uri
        endpoint = urlsplit(
            uri if uri.startswith(("http://", "https://")) else f"http://{uri}"
        )
        scheme = endpoint.scheme
        payload = dict(payload)
        if self.database:
            payload["dbName"] = self.database
        headers = {}
        token = self.api_key
        if not token and os.getenv("MILVUS_USERNAME"):
            token = (
                f"{os.environ['MILVUS_USERNAME']}:{os.getenv('MILVUS_PASSWORD', '')}"
            )
        if token:
            headers["Authorization"] = f"Bearer {token}"
        tls = {}
        if os.getenv("MILVUS_CERTS_PATH"):
            path = os.environ["MILVUS_CERTS_PATH"]
            scheme = "https"
            server_name = os.getenv("MILVUS_SERVER")
            if server_name and server_name.lower() != (endpoint.hostname or "").lower():
                # requests verifies the URL hostname, unlike gRPC's optional
                # server-name override. Never fall back to cleartext or skip
                # certificate verification when these endpoints differ.
                raise MilvusException(
                    message="Milvus REST TLS requires the URI hostname to match MILVUS_SERVER"
                )
            tls = {
                "verify": f"{path}/ca.pem",
                "cert": (f"{path}/client.pem", f"{path}/client.key"),
            }
        base_url = f"{scheme}://{endpoint.netloc}"
        try:
            response = requests.post(
                f"{base_url}/v2/vectordb/jobs/import/{action}",
                json=payload,
                headers=headers,
                timeout=5,
                allow_redirects=False,
                **tls,
            )
            response.raise_for_status()
            result = response.json()
            if result.get("code") != 0 or not isinstance(result.get("data"), dict):
                raise MilvusException(message="Import job metadata is unavailable")
            return result["data"]
        except (requests.RequestException, ValueError) as exc:
            raise MilvusException(message="Import job metadata is unavailable") from exc

    def list_bulk_insert_tasks(
        self,
        limit: Optional[int] = None,
        collection_name: Optional[str] = None,
    ):
        """
        List bulk insert tasks using Milvus REST API v2.

        Milvus 2.4.x has a known bug (Issue #38172) where utility.list_bulk_insert_tasks()
        returns corrupted data (task_id=0). We use the REST API instead.

        Args:
            limit: Maximum number of tasks to return. None means unlimited.
            collection_name: Filter tasks by collection name.

        Returns:
            List of bulk insert task information.
        """
        payload = {}
        if collection_name:
            payload["collectionName"] = collection_name

        try:
            data = self._import_job_request("list", payload)
            records = data.get("records", [])

            # Map REST API response to BulkInsertState objects
            state_map = {
                "Pending": BulkInsertState.ImportPending,
                "InProgress": BulkInsertState.ImportStarted,
                "Completed": BulkInsertState.ImportCompleted,
                "Failed": BulkInsertState.ImportFailed,
            }

            class ImportJob:
                def __init__(self, record):
                    self.task_id = int(record.get("jobId", 0))
                    self.collection_name = record.get("collectionName", "")
                    self.progress = record.get("progress", 0)
                    self.state = state_map.get(
                        record.get("state"), BulkInsertState.ImportUnknownState
                    )
                    self.state_name = record.get("state", "Unknown")
                    self.files = []  # REST API doesn't return file list
                    self.failed_reason = record.get("reason", "")

            tasks = [ImportJob(r) for r in records]

            # Apply limit if specified
            if limit and limit > 0:
                tasks = tasks[:limit]

            return self._bulk_import_visibility.confirm(tasks)

        except Exception as e:
            logger.warning("Error calling Milvus REST API: %s", e)
            return []

    # ---------------------------------------------------------------
    # Internal helpers
    # ---------------------------------------------------------------
    def _cast_field(self, field: Dict[str, Any]) -> MetadataField:
        params = field["params"]
        element_dtype = field.get("element_type")
        return MetadataField(
            name=field["name"],
            dtype=field["type"].name,
            is_partition_key=field.get("is_partition_key", False),
            element_dtype=element_dtype.name if element_dtype is not None else None,
            max_length=params.get("max_length"),
            max_capacity=params.get("max_capacity"),
        )

    def get_metadata_schema(self, collection_name: str) -> MetadataConfig:
        """
        Retrieve the metadata schema configuration for a collection.

        Args:
            collection_name: Name of the collection.

        Returns:
            MetadataConfig object containing the collection's metadata field definitions.
        """
        collection_info = self.client.describe_collection(
            collection_name, using=self.client._using
        )
        return MetadataConfig(
            allow_dynamic_schema=collection_info["enable_dynamic_field"],
            fields=[
                self._cast_field(f)
                for f in collection_info["fields"]
                if f["name"] not in (ID_FIELD, VECTOR_FIELD)
            ],
        )
