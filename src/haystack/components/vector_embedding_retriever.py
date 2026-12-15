# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Collection-aware retrieval with backend-preserving serialization."""

from typing import Any, Dict, List, Optional

import numpy as np

from haystack import Document, component, default_from_dict, default_to_dict
from src.haystack.components.vector_store import (
    VectorDocumentStore,
    document_store_from_dict,
    is_vector_document_store,
)


@component
class VectorEmbeddingRetriever:
    def __init__(
        self,
        *,
        document_store: VectorDocumentStore,
        filters: Optional[Dict[str, Any]] = None,
        top_k: int = 10,
        reconstruct: bool = False,
    ):
        if not is_vector_document_store(document_store):
            raise ValueError("document_store must be a supported vector document store")
        self._document_store = document_store
        self._filters = filters or {}
        self._top_k = int(top_k)
        self._reconstruct = reconstruct

    def to_dict(self) -> Dict[str, Any]:
        return default_to_dict(
            self,
            document_store=self._document_store.to_dict(),
            filters=self._filters,
            top_k=self._top_k,
            reconstruct=self._reconstruct,
        )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VectorEmbeddingRetriever":
        params = dict(data["init_parameters"])
        params["document_store"] = document_store_from_dict(params["document_store"])
        return default_from_dict(cls, {**data, "init_parameters": params})

    @component.output_types(documents=List[List[Document]])
    def run(
        self,
        query_embeddings: List[List[float]],
        index_name: str = "",
        top_k: Optional[int] = None,
        search_params: Dict = {},
        filters: Optional[Dict[str, Any]] = None,
        reconstruct: Optional[bool] = None,
    ) -> Dict[str, List[List[Document]]]:
        return {
            "documents": [
                self._document_store._embedding_retrieval(
                    collection_name=index_name,
                    query_embedding=np.asarray(embedding),
                    filters=self._filters if filters is None else filters,
                    search_params=dict(search_params),
                    top_k=top_k if top_k is not None else self._top_k,
                    return_embedding=(
                        reconstruct if reconstruct is not None else self._reconstruct
                    ),
                )
                for embedding in query_embeddings
            ]
        }
