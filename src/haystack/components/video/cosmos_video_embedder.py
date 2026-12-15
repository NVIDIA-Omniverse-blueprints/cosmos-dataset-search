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

"""Haystack components for embedding videos with CE1 OSS service.

This is the primary video embedding service
"""

import base64
import hashlib
import logging
import math
import re
import subprocess
import tempfile
from copy import copy, deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlsplit, urlunsplit

import requests

from haystack import Document, component
from src.haystack.components.video.video_input import (
    VideoInputNotFoundError,
    materialize_video_input,
)
from src.haystack.serializer import SerializerMixin

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

VIDEO_DATA_URI_PREFIXES = ("data:video/", "data:video_frames/")


class CosmosEmbedInputError(ValueError):
    """A client input rejected during Cosmos-Embed preparation or embedding."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def _is_video_data_uri(value: str) -> bool:
    return value.startswith(VIDEO_DATA_URI_PREFIXES)


def _response_error_detail(response: requests.Response, default: str) -> str:
    try:
        payload = response.json()
    except ValueError:
        return default
    if not isinstance(payload, dict):
        return default
    error = payload.get("error")
    if not isinstance(error, dict):
        return default
    detail = error.get("detail")
    return detail if isinstance(detail, str) and detail else default


DEFAULT_TEMPORAL_PYRAMID = [1, 2, 4]
VIDEO_FRAMES_RE = re.compile(
    r"^data:video_frames/(?P<frame_type>[^;]+);"
    r"(?P<encoding>base64|presigned_url),\{?(?P<frames>.*?)\}?$"
)
VIDEO_PRESIGNED_RE = re.compile(
    r"^data:video/(?P<video_type>[^;]+);presigned_url,(?P<url>.+)$"
)


def _parse_video_frames_input(content: str) -> Tuple[str, str, List[str]]:
    """Parse a Cosmos video_frames input into frame type, encoding, and frames."""
    match = VIDEO_FRAMES_RE.match(content.strip())
    if not match:
        raise ValueError(
            "Expected video_frames input formatted as "
            "data:video_frames/<type>;<base64|presigned_url>,{...}"
        )
    frames = [
        frame.strip() for frame in match.group("frames").split(",") if frame.strip()
    ]
    if not frames:
        raise ValueError("video_frames input must contain at least one frame")
    return match.group("frame_type"), match.group("encoding"), frames


def _build_video_frames_input(
    frame_type: str, encoding: str, frames: Sequence[str]
) -> str:
    return f"data:video_frames/{frame_type};{encoding},{{{','.join(frames)}}}"


def _resample_items(items: Sequence[str], count: int) -> List[str]:
    """Return exactly count items, repeating nearest frames when needed."""
    if count < 1:
        raise ValueError("count must be at least 1")
    if not items:
        raise ValueError("Cannot resample an empty item sequence")
    if count == 1:
        return [items[0]]
    if len(items) == count:
        return list(items)
    if len(items) == 1:
        return [items[0]] * count
    return [items[round(i * (len(items) - 1) / (count - 1))] for i in range(count)]


def _temporal_window_ratios(
    level_windows: int, window_index: int
) -> Tuple[float, float]:
    """Return the fixed bounds of an equal partition as fractions of the clip.

    With N windows and clip duration T, window i spans [i*T/N, (i+1)*T/N].
    T/N is the window length; i*T/N is its start (i is zero-based). Ratios
    also let frame selection work when the clip duration is unknown.
    """
    start_ratio = window_index / level_windows
    end_ratio = (window_index + 1) / level_windows
    return start_ratio, end_ratio


def _select_window_frames(
    frames: Sequence[str],
    level_windows: int,
    window_index: int,
    frames_per_window: int,
) -> List[str]:
    start_ratio, end_ratio = _temporal_window_ratios(level_windows, window_index)
    raw_start = int(math.floor(len(frames) * start_ratio))
    raw_end = int(math.ceil(len(frames) * end_ratio))
    raw_start = min(max(raw_start, 0), len(frames) - 1)
    raw_end = min(max(raw_end, raw_start + 1), len(frames))
    return _resample_items(frames[raw_start:raw_end], frames_per_window)


def _safe_window_document_id(
    source_id: Optional[str], level: int, window_index: int
) -> str:
    seed = source_id or "document"
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", seed).strip("_") or "document"
    digest = hashlib.sha1(seed.encode("utf-8")).hexdigest()[:10]
    prefix = clean[:200]
    return f"{prefix}__tp{level}_{window_index}_{digest}"


class CosmosEmbedClient:
    """Client for CE1 OSS service."""

    def __init__(self, url: str = "localhost:8000"):
        """Initialize the Cosmos-Embed client."""
        self.base_url = url.rstrip("/")
        if not self.base_url.startswith("http"):
            self.base_url = f"http://{self.base_url}"
        self.embeddings_endpoint = f"{self.base_url}/v1/embeddings"

    def embed_videos(self, video_inputs: List[str]) -> List[List[float]]:
        """Embed videos using cosmos-embed service with base64 data or presigned URLs.

        Supports:
        - Single videos: data:video/mp4;presigned_url,<url> or data:video/mp4;base64,<data>
        - Video frames: data:video_frames/<type>;presigned_url,<url1>,<url2>,...
                       or data:video_frames/<type>;base64,<data1>,<data2>,...
        """
        if not video_inputs:
            return []

        if len(video_inputs) > 64:
            raise ValueError("cosmos-embed supports maximum 64 videos per request")

        # Determine request type based on content
        has_base64 = any(";base64," in vi for vi in video_inputs)
        has_presigned = any(";presigned_url," in vi for vi in video_inputs)
        frame_indices = [
            i
            for i, vi in enumerate(video_inputs)
            if vi.startswith("data:video_frames/")
        ]
        has_frames = bool(frame_indices)

        # Validate mixed content types
        if has_base64 and has_presigned:
            raise ValueError(
                "Cannot mix base64 and presigned URL inputs in same request"
            )

        # Raw clips and frame sets use different NIM request formats. Dispatch
        # homogeneous groups, then restore the caller's document ordering.
        if has_frames and len(frame_indices) != len(video_inputs):
            raw_indices = [
                i for i in range(len(video_inputs)) if i not in frame_indices
            ]
            embeddings = [[] for _ in video_inputs]
            for indices in (raw_indices, frame_indices):
                group_embeddings = self.embed_videos([video_inputs[i] for i in indices])
                if len(group_embeddings) != len(indices):
                    raise RuntimeError(
                        "Cosmos-embed returned an unexpected number of embeddings "
                        "for a mixed video input group"
                    )
                for i, embedding in zip(indices, group_embeddings):
                    embeddings[i] = embedding
            return embeddings

        # Handle video frames format
        if has_frames:
            return self._embed_video_frames(video_inputs, has_base64, has_presigned)

        if len(video_inputs) == 1 and has_base64:
            # Single base64 video - use query mode
            payload = {
                "input": video_inputs[0],
                "request_type": "query",
                "encoding_format": "float",
                "model": "nvidia/cosmos-embed1",
            }
        elif has_base64:
            # Multiple base64 videos - use individual query mode calls
            embeddings = []
            for video_input in video_inputs:
                if ";base64," not in video_input:
                    raise ValueError(f"Expected base64 video input, got: {video_input}")
                single_payload = {
                    "input": video_input,
                    "request_type": "query",
                    "encoding_format": "float",
                    "model": "nvidia/cosmos-embed1",
                }
                try:
                    logger.info(
                        f"Sending request to cosmos-embed: {self.embeddings_endpoint}"
                    )
                    response = requests.post(
                        self.embeddings_endpoint,
                        json=single_payload,
                        timeout=300,
                        headers={"Content-Type": "application/json"},
                    )
                    response.raise_for_status()
                    result = response.json()
                    if "error" in result:
                        error_detail = result["error"].get("detail", "Unknown error")
                        error_status = result["error"].get("status_code", 500)
                        raise RuntimeError(
                            f"Cosmos-embed error ({error_status}): {error_detail}"
                        )
                    embeddings.append(result["data"][0]["embedding"])
                except requests.exceptions.Timeout:
                    logger.error("Request to cosmos-embed timed out")
                    raise RuntimeError(
                        "Cosmos-embed service timeout - videos may be too large or service overloaded"
                    )
                except requests.exceptions.ConnectionError:
                    logger.error("Failed to connect to cosmos-embed service")
                    raise RuntimeError(
                        "Cannot connect to cosmos-embed service - check if service is running"
                    )
                except requests.exceptions.HTTPError as e:
                    if e.response.status_code in (400, 422):
                        logger.error("Bad request to cosmos-embed - check video format")
                        raise CosmosEmbedInputError(
                            e.response.status_code,
                            _response_error_detail(
                                e.response, "Invalid video format or request format"
                            ),
                        ) from e
                    elif e.response.status_code == 503:
                        logger.error("Cosmos-embed service unavailable")
                        raise RuntimeError(
                            "Cosmos-embed service temporarily unavailable"
                        )
                    else:
                        logger.error(f"HTTP error from cosmos-embed: {e}")
                        raise RuntimeError(f"Cosmos-embed service error: {e}")
                except requests.exceptions.RequestException as e:
                    logger.error(f"Failed to get embeddings from cosmos-embed: {e}")
                    raise RuntimeError(f"Cosmos-embed service error: {e}")
            return embeddings
        else:
            # Presigned URLs - use bulk_video mode
            for i, video_input in enumerate(video_inputs):
                if ";presigned_url," not in video_input:
                    raise ValueError(
                        f"Video input {i} must be presigned-url formatted: data:video/mp4;presigned_url,<URL>"
                    )
            payload = {
                "input": video_inputs,
                "request_type": "bulk_video",
                "encoding_format": "float",
                "model": "nvidia/cosmos-embed1",
            }

        try:
            response = requests.post(
                self.embeddings_endpoint,
                json=payload,
                timeout=300,
                headers={"Content-Type": "application/json"},
            )
            response.raise_for_status()

            result = response.json()

            # Check for error in response
            if "error" in result:
                error_detail = result["error"].get("detail", "Unknown error")
                error_status = result["error"].get("status_code", 500)
                raise RuntimeError(
                    f"Cosmos-embed error ({error_status}): {error_detail}"
                )

            # Extract embeddings from response
            embeddings = []
            for data_item in result["data"]:
                embeddings.append(data_item["embedding"])

            return embeddings

        except requests.exceptions.Timeout:
            logger.error("Request to cosmos-embed timed out")
            raise RuntimeError(
                "Cosmos-embed service timeout - videos may be too large or service overloaded"
            )
        except requests.exceptions.ConnectionError:
            logger.error("Failed to connect to cosmos-embed service")
            raise RuntimeError(
                "Cannot connect to cosmos-embed service - check if service is running"
            )
        except requests.exceptions.HTTPError as e:
            if e.response.status_code in (400, 422):
                logger.error("Bad request to cosmos-embed - check video format")
                raise CosmosEmbedInputError(
                    e.response.status_code,
                    _response_error_detail(
                        e.response, "Invalid video format or request format"
                    ),
                ) from e
            elif e.response.status_code == 503:
                logger.error("Cosmos-embed service unavailable")
                raise RuntimeError("Cosmos-embed service temporarily unavailable")
            else:
                logger.error(f"HTTP error from cosmos-embed: {e}")
                raise RuntimeError(f"Cosmos-embed service error: {e}")
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to get embeddings from cosmos-embed: {e}")
            raise RuntimeError(f"Cosmos-embed service error: {e}")

    def _embed_video_frames(
        self, video_inputs: List[str], has_base64: bool, has_presigned: bool
    ) -> List[List[float]]:
        """Handle embedding for video frames format.

        Supports two formats:
        - data:video_frames/<type>;presigned_url,<url1>,<url2>,...
        - data:video_frames/<type>;base64,<base64_1>,<base64_2>,...

        Sends video_frames inputs individually with request_type "query". The
        deployed Cosmos Embed service accepts frame inputs in query mode, while
        bulk_video currently rejects generated frame payloads.
        """
        for video_input in video_inputs:
            if not video_input.startswith("data:video_frames/"):
                raise ValueError(f"Expected video_frames format, got: {video_input}")

            # Validate that it uses presigned_url or base64
            if ";presigned_url," not in video_input and ";base64," not in video_input:
                raise ValueError(
                    f"video_frames must use presigned_url or base64 format: {video_input}"
                )

        embeddings = []

        for video_input in video_inputs:
            # Send video_frames format directly as a single input with request_type: query
            payload = {
                "input": [video_input],
                "request_type": "query",
                "encoding_format": "float",
                "model": "nvidia/cosmos-embed1",
            }

            # Make API call for this video's frames
            try:
                logger.info(
                    "Sending video_frames request to cosmos-embed with request_type: query"
                )
                response = requests.post(
                    self.embeddings_endpoint,
                    json=payload,
                    timeout=300,
                    headers={"Content-Type": "application/json"},
                )
                response.raise_for_status()
                result = response.json()

                # Check for error in response
                if "error" in result:
                    error_detail = result["error"].get("detail", "Unknown error")
                    error_status = result["error"].get("status_code", 500)
                    raise RuntimeError(
                        f"Cosmos-embed error ({error_status}): {error_detail}"
                    )

                # Extract embedding (single embedding for the video from frames)
                embeddings.append(result["data"][0]["embedding"])

            except requests.exceptions.Timeout:
                logger.error("Request to cosmos-embed timed out for video frames")
                raise RuntimeError(
                    "Cosmos-embed service timeout - frames may be too large or service overloaded"
                )
            except requests.exceptions.ConnectionError:
                logger.error(
                    "Failed to connect to cosmos-embed service for video frames"
                )
                raise RuntimeError(
                    "Cannot connect to cosmos-embed service - check if service is running"
                )
            except requests.exceptions.HTTPError as e:
                if e.response.status_code in (400, 422):
                    logger.error(
                        "Bad request to cosmos-embed - check video frames format"
                    )
                    raise CosmosEmbedInputError(
                        e.response.status_code,
                        _response_error_detail(
                            e.response, "Invalid video frames format or request format"
                        ),
                    ) from e
                elif e.response.status_code == 503:
                    logger.error("Cosmos-embed service unavailable")
                    raise RuntimeError("Cosmos-embed service temporarily unavailable")
                else:
                    logger.error(f"HTTP error from cosmos-embed: {e}")
                    raise RuntimeError(f"Cosmos-embed service error: {e}")
            except requests.exceptions.RequestException as e:
                logger.error(
                    f"Failed to get embeddings from cosmos-embed for video frames: {e}"
                )
                raise RuntimeError(f"Cosmos-embed service error: {e}")

        return embeddings

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Embed texts using cosmos-embed service."""
        if not texts:
            return []

        if len(texts) > 64:
            raise ValueError("cosmos-embed supports maximum 64 texts per request")

        payload = {
            "input": texts,
            "request_type": "query",
            "encoding_format": "float",
            "model": "nvidia/cosmos-embed1",
        }

        try:
            response = requests.post(
                self.embeddings_endpoint,
                json=payload,
                timeout=60,
                headers={"Content-Type": "application/json"},
            )
            response.raise_for_status()

            result = response.json()

            # Check for error in response
            if "error" in result:
                error_detail = result["error"].get("detail", "Unknown error")
                error_status = result["error"].get("status_code", 500)
                raise RuntimeError(
                    f"Cosmos-embed error ({error_status}): {error_detail}"
                )

            # Extract embeddings from response
            embeddings = []
            for data_item in result["data"]:
                embeddings.append(data_item["embedding"])

            return embeddings

        except requests.exceptions.Timeout:
            logger.error("Request to cosmos-embed timed out")
            raise RuntimeError("Cosmos-embed service timeout")
        except requests.exceptions.ConnectionError:
            logger.error("Failed to connect to cosmos-embed service")
            raise RuntimeError(
                "Cannot connect to cosmos-embed service - check if service is running"
            )
        except requests.exceptions.HTTPError as e:
            if e.response.status_code in (400, 422):
                logger.error("Bad request to cosmos-embed - check text format")
                raise CosmosEmbedInputError(
                    e.response.status_code,
                    _response_error_detail(
                        e.response, "Invalid text format or request format"
                    ),
                ) from e
            elif e.response.status_code == 503:
                logger.error("Cosmos-embed service unavailable")
                raise RuntimeError("Cosmos-embed service temporarily unavailable")
            else:
                logger.error(f"HTTP error from cosmos-embed: {e}")
                raise RuntimeError(f"Cosmos-embed service error: {e}")
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to get text embeddings from cosmos-embed: {e}")
            raise RuntimeError(f"Cosmos-embed service error: {e}")


class CosmosEmbedMixin:
    """Mixin for cosmos-embed functionality."""

    def __init__(self, url: str = "localhost:8000", **kwargs) -> None:
        """Initialize cosmos-embed mixin."""
        self.url = url
        self._client = CosmosEmbedClient(url=url)

    def _get_mime_type_extension(self, mime_type: str) -> str:
        """Get file extension from mime type."""
        mime_to_ext = {
            "video/mp4": "mp4",
            "video/avi": "avi",
            "video/mov": "mov",
            "video/webm": "webm",
        }
        return mime_to_ext.get(mime_type.lower(), "mp4")


@component
class CosmosVideoDocumentEmbedder(SerializerMixin, CosmosEmbedMixin):
    """
    A component for embedding video documents using CE1 OSS service.
    Processes documents in batches of up to 64 videos for optimal performance.
    """

    def __init__(self, batch_size: int = 64, **kwargs):
        """
        Initialize the embedder with configurable batch size.

        Args:
            batch_size: Maximum number of videos to process per cosmos-embed API call (max 64)
            **kwargs: Additional arguments passed to parent classes
        """
        CosmosEmbedMixin.__init__(self, **kwargs)
        if batch_size > 64:
            raise ValueError("cosmos-embed maximum batch size is 64 videos")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.batch_size = batch_size

    @staticmethod
    def input_checks(doc: Document) -> bool:
        """Checks on input documents.
        Accepts:
        - Presigned URLs (http://.../video.mp4)
        - Base64 data URIs (data:video/mp4;base64,...)
        - Video frames (data:video_frames/<type>;presigned_url,... or data:video_frames/<type>;base64,...)
        """
        has_url = isinstance(doc.content, str) and doc.content.startswith("http")
        has_data_uri = isinstance(doc.content, str) and _is_video_data_uri(doc.content)
        if not (has_url or has_data_uri):
            msg = (
                f"Document {getattr(doc, 'id', '<no-id>')} must provide a presigned URL, "
                "base64 data URI, or video_frames format in `content`."
            )
            logger.error(msg)
            raise ValueError(msg)
        return True

    @component.output_types(documents=List[Document])
    def run(self, documents: List[Document]) -> Dict[str, List[Document]]:
        if not documents:
            return {"documents": documents}

        assert all(self.input_checks(inp) for inp in documents)

        total_docs = len(documents)
        logger.info(
            f"Cosmos-embed processing: {total_docs} videos in batches of {self.batch_size}"
        )

        # Process documents in batches to optimize cosmos-embed API usage
        all_new_documents: List[Document] = []
        total_api_calls = 0

        for batch_start in range(0, total_docs, self.batch_size):
            batch_end = min(batch_start + self.batch_size, total_docs)
            batch_docs = documents[batch_start:batch_end]
            batch_size = len(batch_docs)

            logger.debug(
                f"Processing batch {batch_start//self.batch_size + 1}: documents {batch_start+1}-{batch_end}"
            )

            # Prepare inputs for this batch presigned URLs
            video_inputs: List[str] = []
            for doc in batch_docs:
                if isinstance(doc.content, str):
                    if _is_video_data_uri(doc.content):
                        # Already a data URI (base64, presigned_url, or video_frames)
                        video_inputs.append(doc.content)
                    else:
                        # Plain URL - wrap as presigned_url
                        video_inputs.append(
                            f"data:video/mp4;presigned_url,{doc.content}"
                        )
                else:
                    raise ValueError(
                        "Document must provide URL or data URI in content field"
                    )

            if not video_inputs:
                logger.warning(
                    f"No video inputs prepared for batch {batch_start//self.batch_size + 1}"
                )
                continue

            # Single API call for this batch (up to 64 videos)
            embeddings_batch = self._client.embed_videos(video_inputs)
            total_api_calls += 1

            if len(embeddings_batch) != len(batch_docs):
                raise RuntimeError(
                    f"Embeddings batch size {len(embeddings_batch)} does not match "
                    f"document batch size {len(batch_docs)} for batch {batch_start//self.batch_size + 1}."
                )

            # Create new documents with embeddings for this batch
            for doc, embedding in zip(batch_docs, embeddings_batch):
                source_id = doc.id
                meta = deepcopy(doc.meta)
                meta["source_id"] = source_id
                new_doc = Document(embedding=embedding, meta=meta)
                all_new_documents.append(new_doc)

        logger.info(
            f"Cosmos-embed completed: {total_docs} videos processed with {total_api_calls} API calls "
            f"(avg {total_docs/total_api_calls:.1f} videos/call)"
        )

        return {"documents": all_new_documents}


@component
class CosmosPyramidalVideoDocumentEmbedder(SerializerMixin, CosmosEmbedMixin):
    """Embeds temporal windows from video documents with Cosmos-Embed1.

    Each input clip is expanded into one row per temporal pyramid window. The
    default ``[1, 2, 4]`` pyramid stores seven embeddings: the whole clip, two
    half clips, and four quarter clips. Rows share ``parent_clip_id`` so Milvus
    can return the best matching window per original clip at search time.
    """

    def __init__(
        self,
        batch_size: int = 64,
        temporal_pyramid: Optional[List[int]] = None,
        frames_per_window: int = 8,
        ffmpeg_binary: str = "ffmpeg",
        ffprobe_binary: str = "ffprobe",
        ffmpeg_timeout: int = 300,
        url: str = "localhost:8000",
        **kwargs: Any,
    ):
        CosmosEmbedMixin.__init__(self, url=url, **kwargs)
        if batch_size > 64:
            raise ValueError("cosmos-embed maximum batch size is 64 videos")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if frames_per_window < 1:
            raise ValueError("frames_per_window must be at least 1")
        self.batch_size = batch_size
        self.temporal_pyramid = self._validate_temporal_pyramid(
            DEFAULT_TEMPORAL_PYRAMID if temporal_pyramid is None else temporal_pyramid
        )
        self.frames_per_window = frames_per_window
        self.ffmpeg_binary = ffmpeg_binary
        self.ffprobe_binary = ffprobe_binary
        self.ffmpeg_timeout = ffmpeg_timeout
        self.total_windows = sum(self.temporal_pyramid)

    @staticmethod
    def _validate_temporal_pyramid(levels: List[int]) -> List[int]:
        """Copy a valid recipe so callers cannot mutate shared pipeline state."""
        if not levels or any(type(level) is not int or level < 1 for level in levels):
            raise ValueError("temporal_pyramid levels must be positive integers")
        return list(levels)

    @staticmethod
    def input_checks(doc: Document) -> bool:
        """Accept wrapped video URLs before enforcing storage origin policy."""
        if isinstance(doc.content, str) and VIDEO_PRESIGNED_RE.fullmatch(doc.content):
            return True
        return CosmosVideoDocumentEmbedder.input_checks(doc)

    def _duration_from_meta(self, meta: Dict[str, Any]) -> Optional[float]:
        for key in ("duration_seconds", "duration_sec", "duration"):
            value = meta.get(key)
            if value is None:
                continue
            try:
                duration = float(value)
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(duration) and duration > 0:
                return duration
        start = meta.get("start_time")
        end = meta.get("end_time")
        try:
            if start is not None and end is not None:
                duration = float(end) - float(start)
                if math.isfinite(duration) and duration > 0:
                    return duration
        except (TypeError, ValueError, OverflowError):
            return None
        return None

    def _source_url(self, doc: Document) -> Optional[str]:
        """Keep a durable location without credentials, query tokens, or fragments."""
        candidates = [(doc.meta or {}).get("source_url")]
        content = doc.content
        if isinstance(content, str):
            match = VIDEO_PRESIGNED_RE.fullmatch(content)
            candidates.append(match.group("url") if match else content)
        for candidate in candidates:
            if not isinstance(candidate, str) or not candidate.startswith(
                ("http://", "https://")
            ):
                continue
            if "\\" in candidate or any(ord(char) <= 32 for char in candidate):
                continue
            try:
                parsed = urlsplit(candidate)
                if not parsed.hostname:
                    continue
                # Accessing port also rejects malformed authorities.
                _ = parsed.port
                authority = parsed.netloc.rsplit("@", 1)[-1]
                return urlunsplit((parsed.scheme, authority, parsed.path, "", ""))
            except ValueError:
                continue
        return None

    def _video_input_for_ffmpeg(self, content: str, tmp_dir: Path) -> str:
        """Download approved inputs before media tools inspect a local file."""
        try:
            return materialize_video_input(
                content, tmp_dir, timeout_seconds=self.ffmpeg_timeout
            )
        except VideoInputNotFoundError as error:
            raise CosmosEmbedInputError(422, str(error)) from error

    def _probe_duration_seconds(self, video_input: str) -> Optional[float]:
        cmd = [
            self.ffprobe_binary,
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            "mov,matroska,avi",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            video_input,
        ]
        try:
            proc = subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True,
                timeout=min(self.ffmpeg_timeout, 60),
            )
            duration = float(proc.stdout.strip())
            return duration if math.isfinite(duration) and duration > 0 else None
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Could not probe video duration for %s: %s", video_input, exc
            )
            return None

    def _extract_sampled_frames(
        self,
        video_input: str,
        duration_seconds: float,
        tmp_dir: Path,
        frame_prefix: str,
        frame_count: int,
    ) -> List[str]:
        frame_dir = tmp_dir / frame_prefix
        frame_dir.mkdir(parents=True, exist_ok=True)
        duration_seconds = max(duration_seconds, 0.001)
        fps = frame_count / duration_seconds
        output_pattern = frame_dir / "frame_%03d.jpg"
        cmd = [
            self.ffmpeg_binary,
            "-hide_banner",
            "-loglevel",
            "error",
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            "mov,matroska,avi",
            "-i",
            video_input,
            "-t",
            f"{duration_seconds:.6f}",
            "-vf",
            f"fps={fps:.6f}",
            "-frames:v",
            str(frame_count),
            "-q:v",
            "2",
            output_pattern.as_posix(),
        ]
        try:
            subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True,
                timeout=self.ffmpeg_timeout,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                "ffmpeg failed to extract temporal pyramid source frames: "
                f"{exc.stderr.strip() or exc}"
            ) from exc

        frame_paths = sorted(frame_dir.glob("frame_*.jpg"))
        if not frame_paths:
            raise RuntimeError("ffmpeg did not produce any frames for pyramid input")
        frame_payloads = [
            base64.b64encode(path.read_bytes()).decode("utf-8")
            for path in frame_paths[:frame_count]
        ]
        return _resample_items(frame_payloads, frame_count)

    def _window_metadata(
        self,
        doc: Document,
        level: int,
        level_windows: int,
        window_index: int,
        duration_seconds: Optional[float],
        source_input_type: str,
    ) -> Dict[str, Any]:
        """Describe the matching window in result metadata.

        Start, end, and duration use seconds when the clip duration is known,
        otherwise fractions of the clip, as indicated by window_time_unit.
        The ratio fields always use fractions in [0, 1] for metadata
        inspection, filtering, and export; they do not drive ranking.
        """
        start_ratio, end_ratio = _temporal_window_ratios(level_windows, window_index)
        if duration_seconds:
            window_start = start_ratio * duration_seconds
            window_end = end_ratio * duration_seconds
            window_duration = window_end - window_start
            window_time_unit = "seconds"
        else:
            window_start = start_ratio
            window_end = end_ratio
            window_duration = window_end - window_start
            window_time_unit = "relative"

        source_id = doc.id
        # The upload ID is also the identity used by annotations and exclusions.
        # Caller metadata may describe the source but cannot redefine its identity.
        parent_clip_id = source_id

        meta = deepcopy(doc.meta)
        meta["source_id"] = source_id
        meta["parent_clip_id"] = str(parent_clip_id)
        meta.setdefault("clip_id", str(parent_clip_id))
        # Remove even malformed/non-string copied values before replacing them.
        meta.pop("source_url", None)
        source_url = self._source_url(doc)
        if source_url:
            meta["source_url"] = source_url
        meta["pyramid_level"] = level
        meta["pyramid_level_windows"] = level_windows
        meta["window_index"] = window_index
        meta["window_start"] = float(window_start)
        meta["window_end"] = float(window_end)
        # Keep normalized bounds alongside timestamps. Existing pyramidal
        # Milvus schemas also require both ratio fields on insert.
        meta["window_start_ratio"] = float(start_ratio)
        meta["window_end_ratio"] = float(end_ratio)
        meta["window_duration"] = float(window_duration)
        meta["window_time_unit"] = window_time_unit
        meta["frames_per_window"] = self.frames_per_window
        meta["total_windows"] = self.total_windows
        meta["source_input_type"] = source_input_type
        return meta

    def _expand_video_frames_document(
        self,
        doc: Document,
    ) -> List[Tuple[Document, str]]:
        frame_type, encoding, frames = _parse_video_frames_input(doc.content)
        duration_seconds = self._duration_from_meta(doc.meta)
        expanded: List[Tuple[Document, str]] = []
        for level, level_windows in enumerate(self.temporal_pyramid):
            for window_index in range(level_windows):
                window_frames = _select_window_frames(
                    frames,
                    level_windows,
                    window_index,
                    self.frames_per_window,
                )
                video_input = _build_video_frames_input(
                    frame_type,
                    encoding,
                    window_frames,
                )
                meta = self._window_metadata(
                    doc,
                    level,
                    level_windows,
                    window_index,
                    duration_seconds,
                    "video_frames",
                )
                expanded.append(
                    (
                        Document(
                            id=_safe_window_document_id(doc.id, level, window_index),
                            meta=meta,
                        ),
                        video_input,
                    )
                )
        return expanded

    def _expand_video_document(self, doc: Document) -> List[Tuple[Document, str]]:
        duration_from_meta = self._duration_from_meta(doc.meta)
        with tempfile.TemporaryDirectory(prefix="cosmos_pyramid_") as tmp:
            tmp_dir = Path(tmp)
            video_input = self._video_input_for_ffmpeg(doc.content, tmp_dir)
            measured_duration = self._probe_duration_seconds(video_input)
            duration_seconds = measured_duration or duration_from_meta
            if not duration_seconds:
                raise RuntimeError(
                    "Could not determine video duration for temporal pyramid "
                    f"document {doc.id}. Provide duration_seconds metadata or "
                    "a video input ffprobe can inspect."
                )

            source_frame_count = self.frames_per_window * max(self.temporal_pyramid)
            source_frames = self._extract_sampled_frames(
                video_input,
                duration_seconds,
                tmp_dir,
                "source_frames",
                source_frame_count,
            )
            expanded: List[Tuple[Document, str]] = []
            for level, level_windows in enumerate(self.temporal_pyramid):
                for window_index in range(level_windows):
                    frame_payloads = _select_window_frames(
                        source_frames,
                        level_windows,
                        window_index,
                        self.frames_per_window,
                    )
                    window_input = _build_video_frames_input(
                        "jpg",
                        "base64",
                        frame_payloads,
                    )
                    meta = self._window_metadata(
                        doc,
                        level,
                        level_windows,
                        window_index,
                        duration_seconds,
                        "video",
                    )
                    expanded.append(
                        (
                            Document(
                                id=_safe_window_document_id(
                                    doc.id,
                                    level,
                                    window_index,
                                ),
                                meta=meta,
                            ),
                            window_input,
                        )
                    )
        return expanded

    def _expand_document(self, doc: Document) -> List[Tuple[Document, str]]:
        if isinstance(doc.content, str) and doc.content.startswith(
            "data:video_frames/"
        ):
            return self._expand_video_frames_document(doc)
        return self._expand_video_document(doc)

    def _embed_window_inputs(self, video_inputs: List[str]) -> List[List[float]]:
        embeddings: List[Optional[List[float]]] = [None] * len(video_inputs)
        grouped_indices: Dict[str, List[int]] = {}
        for index, video_input in enumerate(video_inputs):
            key = "base64" if ";base64," in video_input else "presigned_url"
            grouped_indices.setdefault(key, []).append(index)

        for indices in grouped_indices.values():
            for batch_start in range(0, len(indices), self.batch_size):
                batch_indices = indices[batch_start : batch_start + self.batch_size]
                batch_inputs = [video_inputs[i] for i in batch_indices]
                batch_embeddings = self._client.embed_videos(batch_inputs)
                if len(batch_embeddings) != len(batch_indices):
                    raise RuntimeError(
                        f"Embeddings batch size {len(batch_embeddings)} does not "
                        f"match window batch size {len(batch_indices)}"
                    )
                for original_index, embedding in zip(batch_indices, batch_embeddings):
                    embeddings[original_index] = embedding

        if any(embedding is None for embedding in embeddings):
            raise RuntimeError("Some temporal pyramid windows were not embedded")
        return [embedding for embedding in embeddings if embedding is not None]

    @component.output_types(documents=List[Document])
    def run(
        self,
        documents: List[Document],
        temporal_pyramid: Optional[List[int]] = None,
    ) -> Dict[str, List[Document]]:
        """Embed one clip at a time using an optional collection-specific recipe."""
        if temporal_pyramid is not None:
            levels = self._validate_temporal_pyramid(temporal_pyramid)
            if levels != self.temporal_pyramid:
                configured = copy(self)
                configured.temporal_pyramid = levels
                configured.total_windows = sum(levels)
                return configured.run(documents)
        if not documents:
            return {"documents": []}

        assert all(self.input_checks(inp) for inp in documents)
        logger.info(
            "Cosmos temporal pyramid processing: %d videos, levels=%s, "
            "%d windows/video",
            len(documents),
            self.temporal_pyramid,
            self.total_windows,
        )

        expanded_docs: List[Document] = []
        for doc in documents:
            # Release each clip's frame payloads before preparing the next one;
            # only result metadata and embeddings accumulate across the upload.
            windows = self._expand_document(doc)
            embeddings = self._embed_window_inputs([value for _, value in windows])
            for index, embedding in enumerate(embeddings):
                expanded_doc = windows[index][0]
                expanded_doc.embedding = embedding
                expanded_docs.append(expanded_doc)
            del windows

        logger.info(
            "Cosmos temporal pyramid completed: %d input docs -> %d window docs",
            len(documents),
            len(expanded_docs),
        )
        return {"documents": expanded_docs}


@component
class CosmosVideoEmbedder(SerializerMixin, CosmosEmbedMixin):
    """
    A component for embedding videos using CE1 OSS service.

    Supports:
    - Presigned URLs: http://example.com/video.mp4
    - Data URIs: data:video/mp4;presigned_url,<url> or data:video/mp4;base64,<data>
    - Video frames: data:video_frames/<type>;presigned_url,<url1>,<url2>,...
                   or data:video_frames/<type>;base64,<data1>,<data2>,...
    """

    @component.output_types(embeddings=List[List[float]])
    def run(self, video_urls: List[str]) -> Dict[str, List[List[float]]]:
        """Embed videos using presigned URLs or video frames."""
        if not video_urls:
            return {"embeddings": []}
        formatted = []
        for url in video_urls:
            if _is_video_data_uri(url):
                # Already formatted (data URI or video_frames)
                formatted.append(url)
            else:
                # Plain URL - wrap as presigned_url
                formatted.append(f"data:video/mp4;presigned_url,{url}")
        embeddings = self._client.embed_videos(formatted)
        return {"embeddings": embeddings}


@component
class CosmosTextEmbedder(SerializerMixin, CosmosEmbedMixin):
    """
    A component for embedding text using CE1 OSS service.
    """

    @component.output_types(embeddings=List[List[float]])
    def run(self, texts: List[str]) -> Dict[str, List[List[float]]]:
        """Embed texts."""
        embeddings = self._client.embed_texts(texts)
        return {"embeddings": embeddings}


@component
class CosmosSessionSegmentEmbedder(SerializerMixin, CosmosEmbedMixin):
    """
    A component for embedding session segments using CE1 OSS service.
    """

    @component.output_types(embeddings=List[List[float]])
    def run(
        self, clips: List[Dict[str, str]]
    ) -> Dict[str, List[List[float]]]:  # Accept dicts from QueryTypeRouter
        """Embed session clips (video segments).
        Note: This component expects clips to be base64-encoded video data strings.
        """
        import json

        video_inputs = []
        for clip in clips:
            # Accept both dict (preferred) and already-formatted base64 strings for backward compatibility
            if isinstance(clip, dict):
                try:
                    # Temporary strategy: turn the JSON representation into a dummy "video" payload.
                    # In production this should be replaced by real clip extraction.
                    clip_json = json.dumps(clip, separators=(",", ":"))
                    b64_payload = base64.b64encode(clip_json.encode()).decode("utf-8")
                    video_inputs.append(f"data:video/mp4;base64,{b64_payload}")
                except Exception as exc:
                    logger.warning("Skipping clip dict %s due to error: %s", clip, exc)
            elif (
                isinstance(clip, str)
                and clip.startswith("data:video/")
                and ";base64," in clip
            ):
                video_inputs.append(clip)
            else:
                logger.warning("Skipping clip without valid data: %s", clip)

        if not video_inputs:
            return {"embeddings": []}

        embeddings = self._client.embed_videos(video_inputs)
        return {"embeddings": embeddings}
