# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Collection-aware writer for the deployment's selected vector backend."""

from typing import Any, Dict, List, Optional

from haystack import Document, component, default_from_dict, default_to_dict
from haystack.document_stores.types import DuplicatePolicy
from src.haystack.components.vector_store import (
    VectorDocumentStore,
    document_store_from_dict,
)


@component
class VectorDocumentWriter:
    def __init__(
        self,
        document_store: VectorDocumentStore,
        policy: DuplicatePolicy = DuplicatePolicy.NONE,
        index_name: str = "",
    ):
        self.document_store = document_store
        self.policy = (
            policy
            if isinstance(policy, DuplicatePolicy)
            else DuplicatePolicy(str(policy).lower())
        )
        self.index_name = index_name

    def to_dict(self) -> Dict[str, Any]:
        return default_to_dict(
            self,
            document_store=self.document_store.to_dict(),
            policy=self.policy.value,
            index_name=self.index_name,
        )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VectorDocumentWriter":
        params = dict(data["init_parameters"])
        params["document_store"] = document_store_from_dict(params["document_store"])
        return default_from_dict(cls, {**data, "init_parameters": params})

    @component.output_types(documents_written=int)
    def run(
        self,
        documents: List[Document],
        policy: Optional[DuplicatePolicy] = None,
        index_name: str = "",
    ) -> Dict[str, int]:
        return {
            "documents_written": self.document_store.write_documents(
                documents=documents,
                policy=policy if policy is not None else self.policy,
                collection_name=index_name or self.index_name,
            )
        }
