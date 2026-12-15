# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replace a source's window set only after its new embeddings are ready."""

from collections import Counter
from typing import Dict, List, Optional

from haystack import Document, component
from haystack.document_stores.types import DuplicatePolicy
from src.haystack.components.vector_document_writer import VectorDocumentWriter
from src.visual_search.common.pyramidal import source_windows_filter


@component
class PyramidalDocumentWriter(VectorDocumentWriter):
    """Write complete window sets through the selected vector-store adapter."""

    @component.output_types(documents_written=int)
    def run(
        self,
        documents: List[Document],
        policy: Optional[DuplicatePolicy] = None,
        index_name: str = "",
    ) -> Dict[str, int]:
        """Validate complete prepared sets before deleting any prior source rows."""
        if not documents:
            return {"documents_written": 0}
        counts = Counter(document.meta.get("source_id") for document in documents)
        ids = set()
        for document in documents:
            source_id = document.meta.get("source_id")
            if (
                not isinstance(source_id, str)
                or not source_id
                or document.meta.get("parent_clip_id") != source_id
                or document.meta.get("total_windows") != counts[source_id]
                or document.embedding is None
                or document.id in ids
            ):
                raise ValueError(
                    "Pyramidal writes require complete embedded window sets with canonical source and parent IDs"
                )
            ids.add(document.id)
        collection_name = index_name or self.index_name
        # Embedding is upstream of this component: decoding/NIM failures never
        # remove the old set. Milvus does not provide a delete+insert transaction.
        self.document_store.delete_documents_by_filter(
            collection_name=collection_name,
            filters=source_windows_filter(list(counts)),
        )
        return VectorDocumentWriter.run(
            self, documents, policy=policy, index_name=collection_name
        )
