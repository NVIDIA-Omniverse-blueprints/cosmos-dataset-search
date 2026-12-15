# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Embed declared camera views with validated identity and camera metadata."""

import logging
from copy import deepcopy
from typing import Any, Dict, List, Optional

from haystack import Document, component
from src.haystack.components.video.cosmos_video_embedder import CosmosEmbedMixin
from src.haystack.serializer import SerializerMixin
from src.visual_search.common.multicamera import (
    MultiCameraConfig,
    legacy_physicalai_config,
    multicamera_document_id,
    normalize_camera_metadata,
)

logger = logging.getLogger(__name__)


def normalize_multicamera_documents(
    documents: List[Document],
    config: MultiCameraConfig,
    *,
    canonical: bool = False,
) -> List[Document]:
    """Normalize raw and pre-embedded inputs before either indexing route."""
    result = []
    identities = set()
    for document in documents:
        metadata = normalize_camera_metadata(document.meta, config, canonical=canonical)
        identity = multicamera_document_id(metadata["clip_id"], metadata["camera_view"])
        if identity in identities:
            raise ValueError(
                "A multicamera batch must contain at most one document per clip and camera view."
            )
        identities.add(identity)
        metadata.setdefault("source_id", document.id)
        normalized = deepcopy(document)
        normalized.id = identity
        normalized.meta = metadata
        result.append(normalized)
    return result


@component
class CosmosMultiCamDocumentEmbedder(SerializerMixin, CosmosEmbedMixin):
    """One input document and embedding per declared camera view.

    The collection supplies camera_config at run time. Existing callers that
    omit it retain the packaged PhysicalAI layout.
    """

    def __init__(self, batch_size: int = 64, **kwargs: Any):
        CosmosEmbedMixin.__init__(self, **kwargs)
        if not 1 <= batch_size <= 64:
            raise ValueError("batch_size must be between 1 and 64 videos")
        self.batch_size = batch_size

    @staticmethod
    def _validate_doc(doc: Document) -> None:
        content = doc.content
        if not isinstance(content, str) or not (
            content.startswith(
                ("http://", "https://", "data:video/", "data:video_frames/")
            )
        ):
            raise ValueError(
                "Multicamera documents require a video URL or video data URI in content."
            )

    @component.output_types(documents=List[Document])
    def run(
        self,
        documents: List[Document],
        camera_config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, List[Document]]:
        config = (
            MultiCameraConfig.model_validate(camera_config)
            if camera_config is not None
            else legacy_physicalai_config()
        )
        documents = normalize_multicamera_documents(documents, config)
        for document in documents:
            self._validate_doc(document)

        result = []
        for start in range(0, len(documents), self.batch_size):
            batch = documents[start : start + self.batch_size]
            inputs = [
                doc.content
                if doc.content.startswith("data:")
                else f"data:video/mp4;presigned_url,{doc.content}"
                for doc in batch
            ]
            embeddings = self._client.embed_videos(inputs)
            if len(embeddings) != len(batch):
                raise RuntimeError(
                    "Embedding count does not match multicamera document count."
                )
            result.extend(
                Document(id=doc.id, embedding=embedding, meta=deepcopy(doc.meta))
                for doc, embedding in zip(batch, embeddings)
            )
        return {"documents": result}
