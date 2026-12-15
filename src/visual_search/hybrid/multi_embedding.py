# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed Nemotron-caption and pyramidal CE1 retrieval through collection search."""

import os
from pathlib import Path
from types import SimpleNamespace

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .adaptive_retrieval import _candidates, canonical_media


class MultiEmbeddingOptions(BaseModel):
    """The request collection supplies captions; this collection supplies CE1 windows."""

    model_config = ConfigDict(extra="forbid")
    video_collection_id: str = Field(min_length=1, max_length=256)

    @field_validator("video_collection_id")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("Video collection ID must not be blank")
        return value


class MultiEmbeddingRetriever:
    """Use existing collection pipelines and retain original full-video media."""

    def __init__(self, options, text_collection, video_collection, retrieve):
        """Bind the fixed branches to an aligned pyramidal collection search."""
        if "cosmos_pyramidal" not in (
            getattr(video_collection, "pipeline", None) or ""
        ):
            raise ValueError(
                "Video collection must use the pyramidal Cosmos CE1 pipeline"
            )
        self.options = options
        self.text_collection = text_collection
        self.video_collection = video_collection
        self.search = retrieve

    async def retrieve(self, query, depth):
        """Normalize clip IDs and reject conflicting media before deduplicating."""
        if set(query) not in ({"text"}, {"video"}):
            raise ValueError(
                "Adaptive retrieval requires exactly one text or video modality"
            )
        text = "text" in query
        collection = self.text_collection if text else self.video_collection
        result = await self.search(collection, query, depth, caption_semantic=text)
        candidates, media_by_clip = [], {}
        for candidate in result.candidates:
            document = candidate.get("retrieval") or {}
            metadata = document.get("metadata") or {}
            # !607 uses the upload document ID, never descriptive clip/video IDs.
            # Full-video embeddings may have generated row IDs, so source_id wins
            # on the caption side. Windows must carry a parent/source upload ID.
            keys = ("source_id",) if text else ("parent_clip_id", "source_id")
            clip = next(
                (metadata[k] for k in keys if metadata.get(k) not in (None, "")),
                candidate["document_id"] if text else None,
            )
            if clip is None or not str(clip).strip():
                raise ValueError("Missing canonical full-video identity")
            clip = str(clip)
            media = candidate["media"]
            if media.get("mime_type") != "video/mp4" or not media.get("uri"):
                raise ValueError(
                    "Multi-embedding scoring requires full MP4 video media"
                )
            descriptor = canonical_media(media)
            if clip in media_by_clip:
                if media_by_clip[clip] != descriptor:
                    raise ValueError("Conflicting candidate media identity")
                continue
            media_by_clip[clip] = descriptor
            candidates.append({**candidate, "document_id": clip})
        # Never silently run the experiment on a shorter branch after deduplication.
        _candidates((c["document_id"] for c in candidates), depth)
        return SimpleNamespace(
            candidates=candidates,
            receipt={
                "options": self.options.model_dump(),
                "collection_id": str(collection.id),
                "embedding": "nemotron3_caption" if text else "pyramidal_ce1",
                "clip_ids": [c["document_id"] for c in candidates],
            },
        )


PYRAMIDAL_PIPELINE = "cosmos_pyramidal_video_search_milvus"


def validate_multi_embedding_runtime(*, required=False):
    """Check installed prerequisites before pipeline loading, without model calls."""
    requested = (
        os.getenv("ADAPTIVE_MULTI_EMBEDDING_ENABLED", "false").strip().lower()
        or "false"
    )
    if requested not in {"true", "false"}:
        raise ValueError("ADAPTIVE_MULTI_EMBEDDING_ENABLED must be true or false")
    if not (required or requested == "true"):
        return
    from ..config import settings

    missing = []
    # Match load_pipelines, including relative paths resolved from the process cwd.
    pipelines_dir = Path(os.getenv("PIPELINES_DIR", "src/visual_search/pipelines"))
    pipeline = pipelines_dir / (PYRAMIDAL_PIPELINE + ".mustache")
    if not pipeline.is_file():
        missing.append("pyramidal CE1 pipeline")
    if missing:
        raise RuntimeError(
            "Multi-embedding prerequisites missing from this application image: "
            + "; ".join(missing)
            + ". Build an application image containing these capabilities before enabling "
            "multi-embedding; deployment configuration alone does not provide them."
        )
    if settings.caption_embed_provider != "nemotron3":
        raise ValueError("Multi-embedding requires CAPTION_EMBED_PROVIDER=nemotron3")


if __name__ == "__main__":
    validate_multi_embedding_runtime(required=True)
    print(
        "Multi-embedding application prerequisites are present; index/service acceptance is still required."
    )
