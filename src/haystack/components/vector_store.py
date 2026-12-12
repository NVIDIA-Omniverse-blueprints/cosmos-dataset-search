# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deployment-wide vector storage selection and component deserialization.

Pipeline identifiers are public API values. Keep them stable while binding their
storage components to the backend selected by the deployment.
"""

import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Optional, Protocol

MILVUS_STORE = "src.haystack.components.milvus.document_store.MilvusDocumentStore"
LANCE_STORE = "src.haystack.components.lancedb.document_store.LanceDBDocumentStore"
_COMPONENT_TYPES = {
    "src.haystack.components.milvus.document_writer.MilvusDocumentWriter": (
        "src.haystack.components.vector_document_writer.VectorDocumentWriter"
    ),
    "src.haystack.components.milvus.embedding_retriever.MilvusEmbeddingRetriever": (
        "src.haystack.components.vector_embedding_retriever.VectorEmbeddingRetriever"
    ),
}


class VectorDocumentStore(Protocol):
    """Shared capabilities used by CVDS's collection-aware pipeline components."""

    client: Any
    embedding_dim: int
    metric_type: str

    def to_dict(self) -> Dict[str, Any]: ...

    def create_index(self, index: str, **kwargs: Any) -> None: ...

    def delete_index(self, index: str) -> None: ...

    def write_documents(self, **kwargs: Any) -> int: ...

    def filter_documents(self, **kwargs: Any) -> list: ...

    def _embedding_retrieval(self, **kwargs: Any) -> list: ...


def selected_backend() -> str:
    """Reject misspellings rather than connecting to an unintended database."""
    backend = os.environ.get("VECTOR_DB_BACKEND", "milvus").strip().lower()
    if backend not in {"milvus", "lancedb"}:
        raise ValueError("VECTOR_DB_BACKEND must be 'milvus' or 'lancedb'.")
    return backend


def lance_uri() -> str:
    """The supported OSS topology is a durable, local POSIX directory."""
    value = os.environ.get("LANCEDB_URI", "").strip()
    if not value or "://" in value or not Path(value).is_absolute():
        raise ValueError(
            "LANCEDB_URI must be an absolute path on a persistent local volume."
        )
    return value


def storage_template_context(context: Dict[str, str]) -> Dict[str, str]:
    """Provide legacy template tokens without requiring a Milvus deployment."""
    context = dict(context)
    if selected_backend() == "lancedb":
        # Rebound before component construction by bind_pipeline_storage().
        context["MILVUS_DOCUMENT_STORE_URI"] = lance_uri()
        context["MILVUS_DB"] = ""
    return context


def bind_pipeline_storage(config: Dict[str, Any]) -> Dict[str, Any]:
    """Bind known storage components, retaining all non-storage pipeline logic."""
    backend = selected_backend()
    uri = lance_uri() if backend == "lancedb" else None
    cache_params = {}
    if backend == "lancedb":
        for variable, parameter in (
            ("LANCEDB_INDEX_CACHE_BYTES", "index_cache_size_bytes"),
            ("LANCEDB_METADATA_CACHE_BYTES", "metadata_cache_size_bytes"),
        ):
            value = os.environ.get(variable, "").strip()
            if value:
                if not value.isascii() or not value.isdecimal():
                    raise ValueError(f"{variable} must be an integer byte count.")
                size = int(value)
                if size > 2**63 - 1:
                    raise ValueError(f"{variable} must be at most {2**63 - 1} bytes.")
                cache_params[parameter] = size

    def bind(value: Any) -> Any:
        if isinstance(value, list):
            return [bind(item) for item in value]
        if not isinstance(value, dict):
            return value
        result = {key: bind(item) for key, item in value.items()}
        component_type = result.get("type")
        if isinstance(component_type, str) and component_type in _COMPONENT_TYPES:
            result["type"] = _COMPONENT_TYPES[component_type]
        if component_type in (MILVUS_STORE, LANCE_STORE) and backend == "lancedb":
            result["type"] = LANCE_STORE
            params = result.setdefault("init_parameters", {})
            # Registries and collection lifecycle locks share one deployment
            # directory, including explicitly authored Lance pipeline entries.
            params["uri"] = uri
            params.update(cache_params)
            if component_type == MILVUS_STORE:
                params.update(api_key=None, database=None)
        elif component_type == LANCE_STORE and backend != "lancedb":
            raise ValueError("A LanceDB pipeline requires VECTOR_DB_BACKEND=lancedb.")
        return result

    return bind(deepcopy(config))


def document_store_from_dict(data: Dict[str, Any]) -> VectorDocumentStore:
    """Deserialize the actual backend recorded in a pipeline component."""
    kind = data.get("type")
    if kind == MILVUS_STORE:
        from src.haystack.components.milvus.document_store import MilvusDocumentStore

        return MilvusDocumentStore.from_dict(data)
    if kind == LANCE_STORE:
        from src.haystack.components.lancedb.document_store import LanceDBDocumentStore

        return LanceDBDocumentStore.from_dict(data)
    raise ValueError(f"Unsupported vector document store type: {kind!r}")


def is_vector_document_store(store: Any) -> bool:
    """Recognize both supported adapters without importing Lance on Milvus runs."""
    from src.haystack.components.milvus.document_store import MilvusDocumentStore

    if isinstance(MilvusDocumentStore, type) and isinstance(store, MilvusDocumentStore):
        return True
    if type(store).__module__.startswith("src.haystack.components.lancedb"):
        from src.haystack.components.lancedb.document_store import LanceDBDocumentStore

        return isinstance(store, LanceDBDocumentStore)
    return False


def is_lance_document_store(store: Any) -> bool:
    return type(store).__module__.startswith("src.haystack.components.lancedb")


def backend_for_store(store: Any) -> Optional[str]:
    if is_lance_document_store(store):
        return "lancedb"
    if is_vector_document_store(store):
        return "milvus"
    return None
