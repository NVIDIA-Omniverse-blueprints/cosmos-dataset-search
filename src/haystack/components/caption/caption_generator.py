# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Caption generation Haystack component for the ingestion pipeline.

Calls a VLM (Vision-Language Model) microservice to generate captions for
video/image documents during indexing. Captions are attached as document
metadata and optionally written to a PostgreSQL FTS store.
"""

import base64
import logging
import mimetypes
import os
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import requests

from haystack import component
from haystack.dataclasses import Document

logger = logging.getLogger(__name__)


def _content_to_data_uri(content: str, timeout: int = 30) -> str:
    """Convert content to a base64 data URI the VLM API can consume.

    Handles these formats:
    - data:video/mp4;base64,... → pass through (already base64)
    - data:video/mp4;presigned_url,http://... → extract URL, fetch, encode
    - http://... → fetch, encode as base64
    - anything else → pass through
    """
    if content.startswith("data:") and ";base64," in content:
        return content

    url_to_fetch = None

    if content.startswith("data:") and ";presigned_url," in content:
        url_to_fetch = content.split(";presigned_url,", 1)[1]
    elif content.startswith("http://") or content.startswith("https://"):
        url_to_fetch = content

    if url_to_fetch:
        resp = requests.get(url_to_fetch, timeout=timeout)
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "")
        if not content_type or content_type in (
            "binary/octet-stream",
            "application/octet-stream",
        ):
            content_type, _ = mimetypes.guess_type(urlparse(url_to_fetch).path)
            content_type = content_type or "video/mp4"
        b64 = base64.b64encode(resp.content).decode("utf-8")
        return f"data:{content_type};base64,{b64}"

    return content


@component
class CaptionGeneratorComponent:
    """Generates captions for documents during ingestion via a VLM microservice.

    The component calls a VLM endpoint with the document content (video URL,
    base64 image, or frames) and attaches the generated caption as metadata.
    If a caption FTS store is configured, the caption is also indexed for
    keyword search.

    Content handling:
        - data: URIs are passed directly to the VLM
        - HTTP/S3 URLs are fetched, base64-encoded, and sent as data URIs
          (necessary when the VLM endpoint cannot reach the URL, e.g.,
          internal LocalStack or private S3)

    Parameters
    ----------
    vlm_url:
        Base URL of an OpenAI-compatible VLM service. Empty disables
        captioning and the component passes documents through unchanged.
    model_name:
        Model identifier for the VLM.
    api_key:
        API key for authentication. Falls back to NVIDIA_API_KEY env var.
    prompt:
        System prompt for caption generation.
    fts_store:
        Optional CaptionFTSStore instance for PostgreSQL FTS indexing.
    timeout:
        HTTP request timeout in seconds.
    """

    def __init__(
        self,
        vlm_url: str,
        model_name: str = "vlm",
        api_key: Optional[str] = None,
        prompt: str = (
            "Describe this scene in detail. Include information about "
            "the environment, objects, people, actions, and any notable events."
        ),
        fts_store: Optional[Any] = None,
        db_url: str = "",
        timeout: int = 60,
    ):
        self.vlm_url = vlm_url.rstrip("/")
        if self.vlm_url.endswith("/v1"):
            self.vlm_url = self.vlm_url[:-3]
        self.model_name = model_name
        self.api_key = api_key or os.environ.get("VLM_INFERENCE_KEY", "")
        self.prompt = prompt
        self._fts_store_explicit = fts_store
        self._fts_store_lazy = None
        self.db_url = db_url or os.environ.get("CAPTION_PG_URL", "")
        self.timeout = timeout

    @property
    def fts_store(self):
        if self._fts_store_explicit is not None:
            return self._fts_store_explicit
        if self._fts_store_lazy is None and self.db_url:
            try:
                from src.haystack.components.caption.caption_fts_store import (
                    CaptionFTSStore,
                )

                self._fts_store_lazy = CaptionFTSStore(self.db_url)
                # Avoid leaking credentials embedded in connection URL
                logger.info("CaptionGenerator: initialized FTS store")
            except Exception as e:
                logger.warning("CaptionGenerator: failed to init FTS store: %s", e)
        return self._fts_store_lazy

    def _generate_caption(self, content: str) -> str:
        """Call the VLM microservice to generate a caption from document content."""
        data_uri = _content_to_data_uri(content, timeout=self.timeout)

        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": self.prompt},
                        {"type": "video_url", "video_url": {"url": data_uri}},
                    ],
                },
            ],
            "max_tokens": 512,
            "temperature": 0.2,
            # Cosmos Reason 2 microservice supports native video input and sampling
            # controls. 1 FPS keeps 20s driving clips under the recommended
            # multimodal token budget while preserving scene progression.
            "media_io_kwargs": {"video": {"fps": 1.0}},
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            resp = requests.post(
                f"{self.vlm_url}/v1/chat/completions",
                json=payload,
                headers=headers,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            logger.warning("Caption generation failed for document: %s", e)
            return ""

    @component.output_types(documents=List[Document])
    def run(
        self,
        documents: List[Document],
        collection_id: Optional[str] = None,
        caption_store: Optional[Any] = None,
    ) -> Dict[str, List[Document]]:
        if not self.vlm_url:
            return {"documents": documents}

        for doc in documents:
            if doc.meta.get("caption"):
                logger.info("Caption already exists for doc %s, skipping", doc.id[:20])
                continue

            content = doc.content or doc.meta.get("source_url", "") or ""
            if not content:
                logger.warning(
                    "No content or source_url for doc %s, skipping caption generation",
                    doc.id[:20],
                )
                continue

            # Content may include presigned URLs with auth tokens; gate the
            # content preview behind LOG_PROMPTS=true (opt-in).
            if os.environ.get("LOG_PROMPTS", "").lower() == "true":
                logger.info(
                    "Generating caption for doc %s, content type: %s, content[:80]: %s",
                    doc.id[:20],
                    type(content).__name__,
                    str(content)[:80],
                )
            else:
                logger.info(
                    "Generating caption for doc %s, content type: %s",
                    doc.id[:20],
                    type(content).__name__,
                )
            caption = self._generate_caption(content)
            logger.info(
                "Caption result for doc %s: %s",
                doc.id[:20],
                f"{len(caption)} chars" if caption else "EMPTY",
            )
            if caption:
                doc.meta["caption"] = caption
                doc.meta["caption_model"] = self.model_name

                store = caption_store or self.fts_store
                if store is not None:
                    if caption_store is None and collection_id:
                        store = store.for_collection(collection_id)
                    if caption_store is not None and hasattr(
                        store, "insert_document_caption"
                    ):
                        store.insert_document_caption(doc)
                        continue
                    store.insert_captions(
                        clip_id=doc.id,
                        caption=caption,
                        model_name=self.model_name,
                        data_source=doc.meta.get("data_source", ""),
                    )

        return {"documents": documents}
