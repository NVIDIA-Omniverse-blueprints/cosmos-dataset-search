# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Haystack components for embedding images with C-Radio microservice.

This module provides components for image embedding using C-Radio microservice,
supporting both pyramidal multi-scale embeddings (35 embeddings/image)
and simple single embeddings (1 embedding/image).
"""

import base64
import io
import logging
import math
from abc import ABC, abstractmethod
from collections import defaultdict
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

import requests
from PIL import Image

from haystack import Document, component
from src.haystack.serializer import SerializerMixin

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Retry configuration
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_DELAY = 1.0  # seconds
DEFAULT_RETRY_BACKOFF = 2.0  # exponential backoff multiplier

# Must stay in lockstep with the c-radio service so we can predict the post-
# preprocess (H, W) of every image and bucket batches accordingly.
CRADIO_PATCH_SIZE = 16
CRADIO_MIN_DIMENSION = CRADIO_PATCH_SIZE
CRADIO_DEFAULT_MAX_PIXELS = 512 * 512


def _snap_down_to_patch(value: int) -> int:
    """Snap value DOWN to the next multiple of CRADIO_PATCH_SIZE (no upsampling)."""
    aligned = (value // CRADIO_PATCH_SIZE) * CRADIO_PATCH_SIZE
    return max(CRADIO_MIN_DIMENSION, aligned)


def _read_image_dimensions_from_input(image_input: str) -> Optional[Tuple[int, int]]:
    """Best-effort header-only read of (width, height) for a bulk-image input.

    Returns ``None`` for inputs we can't introspect without an HTTP fetch (e.g.
    presigned URLs); the caller falls back to a per-image path for those.
    """
    if not isinstance(image_input, str):
        return None
    if image_input.startswith("data:image/") and ";base64," in image_input:
        try:
            b64_part = image_input.split(";base64,", 1)[1]
            with Image.open(io.BytesIO(base64.b64decode(b64_part))) as img:
                return int(img.width), int(img.height)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to read image header from base64 input: %s", exc)
            return None
    return None


def predict_cradio_shape(width: int, height: int, max_pixels: int) -> Tuple[int, int]:
    """Predict (width, height) of an image after C-Radio microservice preprocessing.

    The microservice's ``bulk_image`` endpoint
    rejects batches whose images differ in this predicted shape, so the client
    must group images by this value to form valid batches.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"width and height must be positive, got ({width}, {height})")
    current = width * height
    if current <= max_pixels:
        return _snap_down_to_patch(width), _snap_down_to_patch(height)
    scale = math.sqrt(max_pixels / current)
    return _snap_down_to_patch(int(width * scale)), _snap_down_to_patch(
        int(height * scale)
    )


class CRadioEmbedClient(ABC):
    """HTTP client for C-Radio microservice.

    Provides methods for embedding images and text using the C-Radio microservice API.
    Supports pyramidal patching for multi-scale image embeddings.
    Includes retry logic with exponential backoff for transient failures.
    """

    def __init__(
        self,
        url: str = "localhost:8000",
        max_pixels: Optional[int] = None,
        timeout: int = 300,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_delay: float = DEFAULT_RETRY_DELAY,
        retry_backoff: float = DEFAULT_RETRY_BACKOFF,
    ):
        """Initialize the C-Radio client.

        Args:
            url: Base URL for the C-Radio microservice
            max_pixels: Optional max_pixels override for image inference resolution
            timeout: Request timeout in seconds
            max_retries: Maximum number of retry attempts for transient failures
            retry_delay: Initial delay between retries in seconds
            retry_backoff: Exponential backoff multiplier for retry delays
        """
        self.base_url = url.rstrip("/")
        if not self.base_url.startswith("http"):
            self.base_url = f"http://{self.base_url}"
        self.embeddings_endpoint = f"{self.base_url}/v1/embeddings"
        self.max_pixels = max_pixels
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.retry_backoff = retry_backoff

    def embed_image_with_pyramid(
        self, image_input: str, pyramid: List[List[int]] = None
    ) -> List[Dict[str, Any]]:
        """Embed single image with pyramidal patching.

        Args:
            image_input: Base64 data URI or presigned URL
            pyramid: Pyramid configuration (default: [[1,1], [3,3], [5,5]] = 35 patches)

        Returns:
            List of dicts with 'embedding' and 'patch_metadata' keys
        """
        if pyramid is None:
            pyramid = [[1, 1], [3, 3], [5, 5]]

        payload = {
            "input": self._format_image_input(image_input),
            "request_type": "query",
            "pyramid": pyramid,
            "encoding_format": "float",
        }
        if self.max_pixels is not None:
            payload["max_pixels"] = self.max_pixels

        response = self._send_request(payload)

        # Return structured result with metadata
        results = []
        for item in response:
            results.append(
                {
                    "embedding": item["embedding"],
                    "patch_metadata": item.get("patch_metadata", {}),
                }
            )
        return results

    def embed_images_bulk(self, image_inputs: List[str]) -> List[List[float]]:
        """Embed multiple images (single embedding per image).

        Uses bulk_image request type for efficient batch processing.

        NOTE: The C-Radio microservice ``bulk_image`` endpoint requires every image in a
        single request to preprocess to the same (H, W). Callers that supply
        mixed-resolution inputs MUST pre-bucket them with
        :func:`predict_cradio_shape` and call this method once per shape group.
        See :class:`CRadioSimpleDocumentEmbedder` for a reference implementation.

        Args:
            image_inputs: List of base64 data URIs or presigned URLs (uniform
                post-preprocess shape required)

        Returns:
            List of model-specific embeddings
        """
        if not image_inputs:
            return []

        if len(image_inputs) > 64:
            raise ValueError(
                "C-Radio microservice supports maximum 64 images per request"
            )

        payload = {
            "input": [self._format_image_input(img) for img in image_inputs],
            "request_type": "bulk_image",
            "encoding_format": "float",
        }
        if self.max_pixels is not None:
            payload["max_pixels"] = self.max_pixels

        response = self._send_request(payload)
        return [item["embedding"] for item in response]

    def embed_images_bulk_grouped(
        self,
        image_inputs: List[str],
        widths: Optional[List[int]] = None,
        heights: Optional[List[int]] = None,
        batch_size: int = 64,
    ) -> List[List[float]]:
        """Embed images, automatically grouping by predicted post-preprocess shape.

        Use this when you have a mix of resolutions and want the client to do
        the right thing. Image dimensions are passed in alongside the inputs so
        we don't pay a decode cost here (caller can stash them at ingest time).

        If ``widths``/``heights`` are not provided, each input is decoded once
        with PIL to read its header. Falls back to per-image ``query``
        requests for inputs where dimensions cannot be determined.

        Args:
            image_inputs: List of base64 data URIs or presigned URLs (any
                resolution; this method handles bucketing)
            widths: Optional pre-computed widths aligned with ``image_inputs``
            heights: Optional pre-computed heights aligned with ``image_inputs``
            batch_size: Maximum images per ``bulk_image`` request (max 64)

        Returns:
            List of model-specific embeddings in the same order as
            ``image_inputs``.
        """
        if not image_inputs:
            return []
        if batch_size <= 0 or batch_size > 64:
            raise ValueError("batch_size must be in (0, 64]")
        if widths is not None and len(widths) != len(image_inputs):
            raise ValueError("widths length must match image_inputs length")
        if heights is not None and len(heights) != len(image_inputs):
            raise ValueError("heights length must match image_inputs length")

        effective_max_pixels = self.max_pixels or CRADIO_DEFAULT_MAX_PIXELS

        # Resolve (W, H) for each input.
        dims: List[Optional[Tuple[int, int]]] = []
        for idx, img in enumerate(image_inputs):
            if widths is not None and heights is not None:
                dims.append((int(widths[idx]), int(heights[idx])))
                continue
            dims.append(_read_image_dimensions_from_input(img))

        # Bucket by predicted post-preprocess shape, preserving original index.
        buckets: Dict[Optional[Tuple[int, int]], List[int]] = defaultdict(list)
        for idx, wh in enumerate(dims):
            if wh is None:
                buckets[None].append(idx)
            else:
                buckets[
                    predict_cradio_shape(wh[0], wh[1], effective_max_pixels)
                ].append(idx)

        out: List[Optional[List[float]]] = [None] * len(image_inputs)

        for shape, indices in buckets.items():
            if shape is None:
                continue
            for start in range(0, len(indices), batch_size):
                chunk_idx = indices[start : start + batch_size]
                payload_inputs = [image_inputs[i] for i in chunk_idx]
                embeddings = self.embed_images_bulk(payload_inputs)
                if len(embeddings) != len(chunk_idx):
                    raise RuntimeError(
                        f"Embeddings count {len(embeddings)} != input count "
                        f"{len(chunk_idx)} for shape {shape}"
                    )
                for i, emb in zip(chunk_idx, embeddings):
                    out[i] = emb

        # Unknown-shape fallback: each image goes through bulk_image with a
        # batch of size 1, which trivially satisfies the same-size constraint.
        for idx in buckets.get(None, []):
            emb = self.embed_images_bulk([image_inputs[idx]])
            if len(emb) != 1:
                raise RuntimeError(
                    f"Embeddings count {len(emb)} != 1 for unknown-shape input #{idx}"
                )
            out[idx] = emb[0]

        if any(e is None for e in out):
            raise RuntimeError("Some inputs were not embedded")
        return [e for e in out if e is not None]

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Embed texts using C-Radio microservice.

        Args:
            texts: List of text strings

        Returns:
            List of model-specific embeddings
        """
        if not texts:
            return []

        if len(texts) > 64:
            raise ValueError(
                "C-Radio microservice supports maximum 64 texts per request"
            )

        payload = {
            "input": texts,
            "request_type": "bulk_text",
            "encoding_format": "float",
        }

        response = self._send_request(payload)
        return [item["embedding"] for item in response]

    def _format_image_input(self, image: str) -> str:
        """Format image input as base64 data URI.

        C-Radio microservice only supports base64 encoded images, so presigned URLs
        must be downloaded and converted to base64.

        Args:
            image: Raw image input (URL, base64, or data URI)

        Returns:
            Base64 data URI string (data:image/jpeg;base64,...)
        """
        if image.startswith("data:image/"):
            if ";base64," in image:
                # Already base64 data URI
                return image
            elif ";presigned_url," in image:
                # Extract URL and download
                url = image.split(";presigned_url,", 1)[1]
                return self._download_and_encode(url)
            else:
                return image
        elif image.startswith("http://") or image.startswith("https://"):
            # Presigned URL - download and convert to base64
            return self._download_and_encode(image)
        else:
            # Assume raw base64 data
            return f"data:image/jpeg;base64,{image}"

    def _download_and_encode(self, url: str) -> str:
        """Download image from URL and encode as base64 data URI.

        Args:
            url: HTTP/HTTPS URL to download image from

        Returns:
            Base64 data URI string

        Raises:
            RuntimeError: If download fails
        """
        import base64

        try:
            response = requests.get(url, timeout=self.timeout)
            response.raise_for_status()
            image_data = base64.b64encode(response.content).decode("utf-8")
            # Determine image content type - C-Radio microservice requires data:image/...
            # LocalStack may return binary/octet-stream, so we detect from URL or default to jpeg
            content_type = response.headers.get("Content-Type", "")
            if not content_type.startswith("image/"):
                # Infer from URL extension
                lower_url = url.lower().split("?")[0]
                if lower_url.endswith(".png"):
                    content_type = "image/png"
                elif lower_url.endswith(".gif"):
                    content_type = "image/gif"
                elif lower_url.endswith(".webp"):
                    content_type = "image/webp"
                else:
                    content_type = "image/jpeg"
            return f"data:{content_type};base64,{image_data}"
        except Exception as e:
            raise RuntimeError(f"Failed to download image from {url}: {e}")

    @abstractmethod
    def _send_request(self, payload: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Submit the request and validate the selected model profile."""


class CRadioEmbedMixin:
    """Mixin for C-Radio microservice functionality.

    Provides shared initialization and input validation for C-Radio embedding components.
    """

    def __init__(
        self,
        url: str = "localhost:8000",
        max_pixels: Optional[int] = None,
        timeout: int = 300,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_delay: float = DEFAULT_RETRY_DELAY,
        retry_backoff: float = DEFAULT_RETRY_BACKOFF,
    ) -> None:
        """Initialize C-Radio mixin.

        Args:
            url: C-Radio microservice URL
            max_pixels: Optional max_pixels override for image inference resolution
            timeout: Request timeout in seconds
            max_retries: Maximum number of retry attempts for transient failures
            retry_delay: Initial delay between retries in seconds
            retry_backoff: Exponential backoff multiplier for retry delays
        """
        self.url = url
        self.max_pixels = max_pixels
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.retry_backoff = retry_backoff

    @staticmethod
    def input_checks(doc: Document) -> bool:
        """Validate input document has image content.

        Shared validation logic for all C-Radio document embedders.

        Args:
            doc: Haystack Document to validate

        Returns:
            True if valid

        Raises:
            ValueError: If document lacks valid image content
        """
        has_url = isinstance(doc.content, str) and doc.content.startswith("http")
        has_b64 = isinstance(doc.content, str) and ";base64," in doc.content
        has_presigned = (
            isinstance(doc.content, str) and ";presigned_url," in doc.content
        )
        has_blob = doc.blob is not None
        if not (has_url or has_b64 or has_presigned or has_blob):
            raise ValueError(
                f"Document {getattr(doc, 'id', '<no-id>')} must provide "
                "a presigned URL, base64 data URI, or blob in `content`."
            )
        return True

    @staticmethod
    def _safe_source_url(doc: Document) -> Optional[str]:
        """Return a value safe to persist as Milvus dynamic meta `source_url`.

        Milvus rejects any single dynamic field value longer than 65536 bytes.
        Base64 data URIs for typical photos are 100K+, so they must never be
        written into a dynamic metadata field. Preference order:

        1. Caller-provided ``meta["source_url"]`` (e.g. an S3 presigned URL set
           by the seed/upload code path). This is the desired long-term ref.
        2. ``doc.content`` only when it looks like a plain URL (``http``/``https``).
        3. ``None`` otherwise (e.g. base64 / presigned_url data URIs, blob inputs).
        """
        meta_url = (doc.meta or {}).get("source_url")
        if isinstance(meta_url, str) and meta_url.startswith(("http://", "https://")):
            return meta_url
        content = doc.content
        if isinstance(content, str) and content.startswith(("http://", "https://")):
            return content
        return None


class CRadioPyramidDocumentEmbedder(SerializerMixin, CRadioEmbedMixin):
    """
    Embeds image documents using C-Radio microservice with pyramidal patching.

    For each input document (1 image), generates N output documents
    where N = sum of patches (e.g., 35 for [[1,1], [3,3], [5,5]]).

    Each output document has:
    - embedding: model-specific vector
    - meta.image_id: UUID linking all patches from same image
    - meta.source_id: original document ID
    - meta.pyramid_level: which level (0, 1, 2)
    - meta.patch_row: row index in grid
    - meta.patch_col: column index in grid
    - meta.patch_index: global patch index (0-34)
    """

    def __init__(
        self,
        url: str = "localhost:8000",
        pyramid: List[List[int]] = None,
        batch_size: int = 1,  # Process one image at a time for pyramid
        max_pixels: Optional[int] = None,
        timeout: int = 300,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_delay: float = DEFAULT_RETRY_DELAY,
        retry_backoff: float = DEFAULT_RETRY_BACKOFF,
    ):
        """Initialize the pyramid document embedder.

        Args:
            url: C-Radio microservice URL
            pyramid: Pyramid configuration (default: [[1,1], [3,3], [5,5]])
            batch_size: Number of images to process at a time (default: 1)
            max_pixels: Optional max_pixels override for image inference resolution
            timeout: Request timeout in seconds
            max_retries: Maximum retry attempts for transient failures
            retry_delay: Initial retry delay in seconds
            retry_backoff: Exponential backoff multiplier
        """
        CRadioEmbedMixin.__init__(
            self,
            url=url,
            max_pixels=max_pixels,
            timeout=timeout,
            max_retries=max_retries,
            retry_delay=retry_delay,
            retry_backoff=retry_backoff,
        )
        if pyramid is None:
            pyramid = [[1, 1], [3, 3], [5, 5]]
        self.pyramid = pyramid
        self.batch_size = batch_size

        # Calculate total patches
        self.total_patches = sum(r * c for r, c in pyramid)
        logger.info(
            f"CRadioPyramidDocumentEmbedder: {len(pyramid)} levels, {self.total_patches} patches/image"
        )

    # input_checks inherited from CRadioEmbedMixin

    @component.output_types(documents=List[Document])
    def run(self, documents: List[Document]) -> Dict[str, List[Document]]:
        """Process documents and generate pyramid embeddings.

        Input: N documents (images)
        Output: N * 35 documents (patch embeddings with image_id linkage)

        Args:
            documents: List of image documents to embed

        Returns:
            Dictionary with 'documents' key containing expanded documents
        """
        if not documents:
            return {"documents": documents}

        assert all(self.input_checks(doc) for doc in documents)

        total_docs = len(documents)
        logger.info(
            f"CRadioPyramid: Processing {total_docs} images → {total_docs * self.total_patches} patch documents"
        )

        all_new_documents: List[Document] = []

        for doc in documents:
            # Generate unique image_id for this image
            image_id = str(uuid4())
            source_id = doc.id

            # Get image content
            if doc.blob is not None:
                b64_data = base64.b64encode(doc.blob.data).decode("utf-8")
                mime_type = doc.blob.mime_type or "image/jpeg"
                image_input = f"data:{mime_type};base64,{b64_data}"
            elif isinstance(doc.content, str):
                image_input = doc.content
            else:
                raise ValueError(f"Document {doc.id} has no valid image content")

            # Get pyramid embeddings (35 results by default)
            pyramid_results = self._client.embed_image_with_pyramid(
                image_input, pyramid=self.pyramid
            )

            if len(pyramid_results) != self.total_patches:
                raise RuntimeError(
                    f"Expected {self.total_patches} patches, got {len(pyramid_results)}"
                )

            # Create one document per patch embedding
            for patch_idx, result in enumerate(pyramid_results):
                patch_meta = result.get("patch_metadata", {})

                meta = deepcopy(doc.meta)
                meta["image_id"] = image_id  # KEY: links all patches to same image
                meta["source_id"] = source_id  # Original document ID
                # Never persist a `data:` URI here (e.g. inline base64 JPEG):
                # those exceed Milvus's 65536-byte dynamic-field limit and cause
                # the entire collection insert to fail. Prefer a caller-supplied
                # http(s) URL from upstream metadata; fall back to None.
                meta["source_url"] = self._safe_source_url(doc)
                meta["pyramid_level"] = patch_meta.get("level", 0)
                meta["patch_row"] = patch_meta.get("row", 0)
                meta["patch_col"] = patch_meta.get("col", 0)
                meta["patch_index"] = patch_idx
                meta["total_patches"] = self.total_patches

                # Create new document with embedding
                new_doc = Document(
                    id=f"{image_id}_patch_{patch_idx}",  # Unique ID per patch
                    embedding=result["embedding"],
                    meta=meta,
                )
                all_new_documents.append(new_doc)

        logger.info(
            f"CRadioPyramid: Generated {len(all_new_documents)} patch documents"
        )
        return {"documents": all_new_documents}


class CRadioSimpleDocumentEmbedder(SerializerMixin, CRadioEmbedMixin):
    """
    Embeds image documents using C-Radio microservice (single embedding per image).

    For each input document, generates exactly one output document
    with a model-specific global embedding.

    The C-Radio microservice ``bulk_image`` endpoint requires that every image in a
    single request preprocess to the same (H, W) tensor. We honour that by
    predicting the post-preprocess shape for each input (mirroring the microservice's
    ``compute_target_dimensions``) and grouping inputs into per-shape batches
    before issuing requests. This keeps batching lossless for mixed-resolution
    datasets without touching the frozen microservice container.
    """

    def __init__(
        self,
        url: str = "localhost:8000",
        batch_size: int = 64,
        max_pixels: Optional[int] = None,
        timeout: int = 300,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_delay: float = DEFAULT_RETRY_DELAY,
        retry_backoff: float = DEFAULT_RETRY_BACKOFF,
    ):
        """Initialize the simple document embedder.

        Args:
            url: C-Radio microservice URL
            batch_size: Maximum images per API call (max 64)
            max_pixels: Optional max_pixels override for image inference resolution.
                Also used as the bucketing key for shape-grouped batching.
            timeout: Request timeout in seconds
            max_retries: Maximum retry attempts for transient failures
            retry_delay: Initial retry delay in seconds
            retry_backoff: Exponential backoff multiplier
        """
        CRadioEmbedMixin.__init__(
            self,
            url=url,
            max_pixels=max_pixels,
            timeout=timeout,
            max_retries=max_retries,
            retry_delay=retry_delay,
            retry_backoff=retry_backoff,
        )
        if batch_size > 64:
            raise ValueError("C-Radio microservice maximum batch size is 64 images")
        self.batch_size = batch_size

    # input_checks inherited from CRadioEmbedMixin

    def _doc_to_image_input(self, doc: Document) -> str:
        """Materialize the doc into the string form ``embed_images_bulk`` expects."""
        if doc.blob is not None:
            b64_data = base64.b64encode(doc.blob.data).decode("utf-8")
            mime_type = doc.blob.mime_type or "image/jpeg"
            return f"data:{mime_type};base64,{b64_data}"
        if isinstance(doc.content, str):
            return doc.content
        raise ValueError(
            f"Document {getattr(doc, 'id', '<no-id>')} has no valid image content"
        )

    def _resolve_image_dimensions(self, doc: Document) -> Optional[Tuple[int, int]]:
        """Return (width, height) for ``doc`` without fully decoding pixels.

        Order of resolution:
        1. ``doc.meta["image_width"]`` / ``image_height`` if the ingest layer
           pre-populated them (preferred — no extra I/O).
        2. PIL header read of the blob (lazy, does not load pixel data).
        3. ``None`` if the doc only has a remote URL we can't cheaply HEAD here;
           the caller falls back to a one-image-per-request path.
        """
        meta = doc.meta or {}
        w = meta.get("image_width")
        h = meta.get("image_height")
        if isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0:
            return w, h

        if doc.blob is not None:
            try:
                with Image.open(io.BytesIO(doc.blob.data)) as img:
                    return int(img.width), int(img.height)
            except Exception as exc:  # noqa: BLE001 — log and fall through
                logger.warning(
                    "CRadioSimple: failed to read image header from blob for "
                    "doc %s: %s",
                    getattr(doc, "id", "<no-id>"),
                    exc,
                )
                return None

        if (
            isinstance(doc.content, str)
            and doc.content.startswith("data:image/")
            and ";base64," in doc.content
        ):
            try:
                b64_part = doc.content.split(";base64,", 1)[1]
                with Image.open(io.BytesIO(base64.b64decode(b64_part))) as img:
                    return int(img.width), int(img.height)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "CRadioSimple: failed to read image header from base64 for "
                    "doc %s: %s",
                    getattr(doc, "id", "<no-id>"),
                    exc,
                )
                return None

        return None

    @component.output_types(documents=List[Document])
    def run(self, documents: List[Document]) -> Dict[str, List[Document]]:
        """Process documents and generate single embeddings.

        Args:
            documents: List of image documents to embed

        Returns:
            Dictionary with 'documents' key containing embedded documents
        """
        if not documents:
            return {"documents": documents}

        assert all(self.input_checks(doc) for doc in documents)

        total_docs = len(documents)
        effective_max_pixels = self.max_pixels or CRADIO_DEFAULT_MAX_PIXELS

        # Bucket documents by their predicted post-preprocess shape. Docs whose
        # dimensions we can't determine cheaply (e.g. raw presigned URLs without
        # cached metadata) go into a special "unknown" bucket and are sent one
        # at a time — still correct, just less efficient.
        buckets: Dict[Optional[Tuple[int, int]], List[Document]] = defaultdict(list)
        for doc in documents:
            dims = self._resolve_image_dimensions(doc)
            if dims is None:
                buckets[None].append(doc)
                continue
            shape = predict_cradio_shape(dims[0], dims[1], effective_max_pixels)
            buckets[shape].append(doc)

        n_known = sum(len(v) for k, v in buckets.items() if k is not None)
        n_unknown = len(buckets.get(None, []))
        logger.info(
            "CRadioSimple: %d docs grouped into %d shape buckets (%d known dims, "
            "%d unknown dims sent per-image); max_pixels=%d",
            total_docs,
            sum(1 for k in buckets if k is not None),
            n_known,
            n_unknown,
            effective_max_pixels,
        )

        # Preserve input ordering on the output side.
        indexed_docs = {id(doc): idx for idx, doc in enumerate(documents)}
        results: List[Optional[Document]] = [None] * total_docs

        def _emit(doc: Document, embedding: List[float]) -> None:
            meta = deepcopy(doc.meta)
            meta["source_id"] = doc.id
            # Never persist a `data:` URI here (e.g. inline base64 JPEG):
            # those exceed Milvus's 65536-byte dynamic-field limit and cause
            # the entire collection insert to fail. Prefer a caller-supplied
            # http(s) URL from upstream metadata; fall back to None.
            meta["source_url"] = self._safe_source_url(doc)
            results[indexed_docs[id(doc)]] = Document(embedding=embedding, meta=meta)

        # Issue larger buckets first so any misconfiguration fails fast and
        # logging stays informative.
        ordered_shapes = sorted(
            (k for k in buckets if k is not None),
            key=lambda key: -len(buckets[key]),
        )
        for shape in ordered_shapes:
            bucket = buckets[shape]
            for start in range(0, len(bucket), self.batch_size):
                chunk = bucket[start : start + self.batch_size]
                inputs = [self._doc_to_image_input(d) for d in chunk]
                embeddings = self._client.embed_images_bulk(inputs)
                if len(embeddings) != len(chunk):
                    raise RuntimeError(
                        f"Embeddings count {len(embeddings)} != document count "
                        f"{len(chunk)} for shape {shape}"
                    )
                for d, emb in zip(chunk, embeddings):
                    _emit(d, emb)

        # Fallback path for docs whose dimensions we couldn't predict locally.
        # bulk_image with one input is accepted by the microservice and always satisfies
        # the same-size requirement trivially.
        for doc in buckets.get(None, []):
            inputs = [self._doc_to_image_input(doc)]
            embeddings = self._client.embed_images_bulk(inputs)
            if len(embeddings) != 1:
                raise RuntimeError(
                    f"Embeddings count {len(embeddings)} != 1 for unknown-shape doc "
                    f"{getattr(doc, 'id', '<no-id>')}"
                )
            _emit(doc, embeddings[0])

        # All slots must be filled by now; type guard for callers.
        if any(r is None for r in results):
            missing = sum(1 for r in results if r is None)
            raise RuntimeError(f"CRadioSimple: {missing} docs were not embedded")

        out: List[Document] = [r for r in results if r is not None]
        logger.info("CRadioSimple: Generated %d documents", len(out))
        return {"documents": out}


class CRadioImageEmbedder(SerializerMixin, CRadioEmbedMixin):
    """Embed images (URLs or base64) to single embedding per image.

    Used for query-time image embedding in search pipelines.
    """

    def __init__(
        self,
        url: str = "localhost:8000",
        max_pixels: Optional[int] = None,
        timeout: int = 300,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_delay: float = DEFAULT_RETRY_DELAY,
        retry_backoff: float = DEFAULT_RETRY_BACKOFF,
    ):
        CRadioEmbedMixin.__init__(
            self,
            url=url,
            max_pixels=max_pixels,
            timeout=timeout,
            max_retries=max_retries,
            retry_delay=retry_delay,
            retry_backoff=retry_backoff,
        )

    @component.output_types(embeddings=List[List[float]])
    def run(self, image_urls: List[str]) -> Dict[str, List[List[float]]]:
        """Embed images and return embeddings.

        Uses shape-grouped batching so that callers can pass images of mixed
        resolutions without tripping the microservice's ``IMAGE_SIZE_MISMATCH`` guard.

        Args:
            image_urls: List of image URLs or base64 data URIs

        Returns:
            Dictionary with 'embeddings' key containing list of embeddings
        """
        if not image_urls:
            return {"embeddings": []}
        embeddings = self._client.embed_images_bulk_grouped(image_urls)
        return {"embeddings": embeddings}


class CRadioTextEmbedder(SerializerMixin, CRadioEmbedMixin):
    """Embed texts to model-specific embeddings.

    Used for query-time text embedding in search pipelines.
    """

    @component.output_types(embeddings=List[List[float]])
    def run(self, texts: List[str]) -> Dict[str, List[List[float]]]:
        """Embed texts and return embeddings.

        Args:
            texts: List of text strings

        Returns:
            Dictionary with 'embeddings' key containing list of embeddings
        """
        if not texts:
            return {"embeddings": []}
        embeddings = self._client.embed_texts(texts)
        return {"embeddings": embeddings}
