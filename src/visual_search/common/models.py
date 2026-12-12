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

import enum
import math
import os
import re
from datetime import datetime
from enum import Enum
from http import HTTPStatus
from typing import Annotated, Any, Dict, List, Literal, Optional, Set, Tuple, Union
from urllib.parse import urlsplit
from uuid import UUID
from uuid import uuid4 as uuid_factory

from fastapi import HTTPException, Path
from pydantic import AfterValidator, BaseModel, Field, HttpUrl
from pydantic import JsonValue
from pydantic import JsonValue as MetadataJsonValue
from pydantic import constr, root_validator, validator

from src.haystack.components.document_identity import reject_upload_identity
from src.haystack.components.filtering_models import (
    ClassifierInputError,
    validate_classifier_weights,
)
from src.haystack.components.milvus.schema_utils import MetadataConfig
from src.visual_search.common.multicamera import (
    MULTICAMERA_PIPELINE,
    CameraAdvice,
    CameraAdvisorConfig,
    CameraBundleConfig,
    CameraRerankerConfig,
    MultiCameraConfig,
)
from src.visual_search.common.refinement_contract import (
    RefinementContext,
    RefinementResultSummary,
)
from src.visual_search.exceptions import InputValidationError

SUPPORTED_CAMERAS: List[str] = [
    "camera_front_wide_120fov",
    "camera_rear_left_70fov",
    "camera_rear_right_70fov",
    "camera_cross_left_120fov",
    "camera_cross_right_120fov",
    "camera_left_fisheye_200fov",
    "camera_right_fisheye_200fov",
    "camera_front_fisheye_200fov",
    "camera_rear_fisheye_200fov",
    "camera_rear_tele_30fov",
    "camera_front_tele_30fov",
    "episode_based",  # no camera needed for episode pipeline
]


class MaglevConfig:
    def __init__(self):
        env = os.getenv("ENV", "dev")
        self.host = "maglev.nvda.ai"
        self.env = env
        if env == "cn-prod":
            self.host = "maglev.cn.nvda.ai"

        self.authn_host = f"{self.host}/authn/v1"

    def get_maglev_workflow_link(self, workflow_name: str):
        return f"https://{self.host}/ide/workflows/workflow/{workflow_name}"


maglev_config = MaglevConfig()


def validate_video_frames_format(content: str) -> Tuple[str, int]:
    """Validate video_frames format and count frames.

    Shared validation logic for both ingestion and search.

    Expected formats:
        data:video_frames/<type>;base64,{<frame1>,<frame2>,...,<frame8>}
        data:video_frames/<type>;presigned_url,{<url1>,<url2>,...,<url8>}

    Args:
        content: The video_frames content string

    Returns:
        Tuple of (normalized_content, frame_count)

    Raises:
        ValueError: If format is invalid
    """
    # Check for presigned_url format
    presigned_match = re.match(
        r"data:video_frames/(\w+);presigned_url,\s*\{?(.+?)\}?$", content
    )
    if presigned_match:
        frame_type, frames_data = presigned_match.groups()
        frames_data = frames_data.strip()
        if frames_data.startswith("{"):
            frames_data = frames_data[1:]
        if frames_data.endswith("}"):
            frames_data = frames_data[:-1]

        frames = [f.strip() for f in frames_data.split(",")]
        normalized = (
            f"data:video_frames/{frame_type};presigned_url,{{{','.join(frames)}}}"
        )
        return normalized, len(frames)

    # Check for base64 format
    base64_match = re.match(r"data:video_frames/(\w+);base64,\s*\{?(.+?)\}?$", content)
    if base64_match:
        frame_type, frames_data = base64_match.groups()
        frames_data = frames_data.strip()
        if frames_data.startswith("{"):
            frames_data = frames_data[1:]
        if frames_data.endswith("}"):
            frames_data = frames_data[:-1]

        frames = [f.strip() for f in frames_data.split(",")]
        normalized = f"data:video_frames/{frame_type};base64,{{{','.join(frames)}}}"
        return normalized, len(frames)

    # Invalid format
    raise ValueError(
        "Invalid video_frames format. Expected: "
        "data:video_frames/<type>;base64,{...} or data:video_frames/<type>;presigned_url,{...}"
    )


# Public collection IDs are also native registry keys (Milvus VARCHAR(64)).
# Reject names that would need storage normalization instead of changing identity.
CollectionId = Annotated[
    str, Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$")
]


def _validate_document_id(value: str) -> str:
    if len(value.encode("utf-8")) > 255:
        raise ValueError("Document ID must be at most 255 UTF-8 bytes")
    return value


# Some JSON Schema regex engines let '$' match before a final newline. Reuse
# this exclusion on FastAPI Path fields, which override Field schema extras.
DOCUMENT_ID_SCHEMA_EXTRA = {"not": {"pattern": r"[\x00-\x1f\x7f]"}}


DocumentId = Annotated[
    str,
    # PyMilvus get/delete interpolate IDs into literals. Keep quote and escape
    # characters out of this shared API contract rather than accepting IDs that
    # its native lookup cannot safely address.
    # Require a non-dot character or at least three dots. This excludes the
    # URL-normalized segments '.' and '..' in both runtime and OpenAPI without
    # lookarounds, which Pydantic's Rust regex engine does not support.
    Field(
        min_length=1,
        max_length=255,
        pattern=(
            r"""^(?:[^/\\"'\x00-\x1f\x7f]*"""
            r"""[^./\\"'\x00-\x1f\x7f]"""
            r"""[^/\\"'\x00-\x1f\x7f]*|\.{3,})$"""
        ),
        json_schema_extra=DOCUMENT_ID_SCHEMA_EXTRA,
    ),
    AfterValidator(_validate_document_id),
]


# Restrictions for existing collection, pipeline and other simple ID paths.
def make_path_with_id_restrictions(description: str) -> Any:
    return Path(
        pattern=r"^[a-zA-Z0-9_-]+$",
        max_length=100,
        description=description,
    )


class ErrorResponse(BaseModel):
    object: str = "error"
    message: str
    detail: Optional[Union[dict, str]] = {}
    type: str


# Collection data model -
#  id - identifier for the collection
#  pipeline - name of the pipeline associated with the collection
#
# To achieve the desired API experience - only pipeline required on input,
# id always provided on output.
#
class CollectionBase(BaseModel):
    pipeline: str = Field(description="The pipeline of the collection.")
    name: str = Field(description="A name for the collection. Intended for people.")
    tags: Optional[dict] = Field(
        description="The key-value pair tags associated with the collection.",
        default=None,
    )
    init_params: Optional[dict] = Field(
        description="The init params for collection.",
        default=None,
    )

    cameras: Optional[str] = Field(
        default="camera_front_wide_120fov",
        description="Comma seperated list of camera sensors to index.",
    )

    @root_validator(pre=True)
    def validate_multicamera_config(cls, values):
        if values.get("pipeline") != MULTICAMERA_PIPELINE:
            return values
        init_params = values.get("init_params") or {}
        if "multicamera" in init_params:
            config = MultiCameraConfig.model_validate(init_params["multicamera"])
            requested = values.get("cameras")
            if requested is not None and requested.split(",") != config.camera_names:
                raise ValueError(
                    "cameras must match init_params.multicamera.cameras in order."
                )
            values = dict(values)
            values["init_params"] = {**init_params, "multicamera": config.model_dump()}
            values["cameras"] = ",".join(config.camera_names)
        return values

    @validator("cameras", pre=True, always=True)
    def validate_cameras(cls: Any, v: Any, values: Dict) -> Any:
        if values.get("pipeline") == MULTICAMERA_PIPELINE and (
            values.get("init_params") or {}
        ).get("multicamera"):
            return v
        return validate_cameras_list(v)


# The Collection type used as input to the API
class CollectionCreate(CollectionBase):
    """
    Create a new collection with the given name and pipeline. for example

    {
      "pipeline": "patched_image_search_milvus",
      "name": "custom_param_collection",
      "collection_config": {
        "num_partitions": 10,
        "num_shards": 2,
        "properties": {
          "mmap.enabled": true
        }
      },
      "index_config": {
        "index_type": "IVF_SQ8",
        "params": {
          "params": {
            "nlist": 2048
          },
          "mmap.enabled": true
        }
      },
      "metadata_config": {
        "allow_dynamic_schema": True,
        "fields": [
            {
                "name": "session_id",
                "dtype": "VARCHAR",
                "max_length": 36,
                "is_partition_key": True,
            },
        ]
      }
    }
    """

    collection_config: Dict = {}
    index_config: Dict = {}
    metadata_config: MetadataConfig = MetadataConfig()

    @root_validator(pre=True)
    def require_multicamera_schema(cls, values):
        if values.get("pipeline") == MULTICAMERA_PIPELINE and not (
            values.get("init_params") or {}
        ).get("multicamera"):
            raise ValueError(
                "New multicamera collections require init_params.multicamera with an explicit camera layout."
            )
        return values


# The Collection type used as a confirmation of deletion
class CollectionDelete(CollectionBase):
    pass


# The Collection type returned from the API
class Collection(CollectionBase):
    """A collection of documents."""

    id: str = Field(description="The ID of the collection.")
    created_at: datetime = Field(
        description="The date and time the collection was created.",
    )

    @validator("id", pre=True)
    def coerce_uuid_to_str(cls: Any, value: Any) -> Any:
        if isinstance(value, UUID):
            return str(value)
        return value


# The Collection type used for name updates
class CollectionPatch(BaseModel):
    """A request to update the name of a collection."""

    name: Optional[str] = Field(
        description="A new name for the collection. Intended for people.", default=None
    )
    tags: Optional[dict] = Field(
        description="The key-value pair tags associated with the collection.",
        default=None,
    )
    camera_advisor: Optional[CameraAdvisorConfig] = Field(
        default=None,
        description="Camera advisor settings to update; indexed camera layout stays fixed.",
    )
    camera_reranker: Optional[CameraRerankerConfig] = Field(
        default=None,
        description="Selected-camera instructions for VLM evidence and LLM rubric judging.",
    )
    camera_view_bundle: Optional[CameraBundleConfig] = Field(
        default=None,
        description="Parent view budget and declared camera time alignment.",
    )

    @root_validator(skip_on_failure=True)
    def check_patch(cls: Any, v: Any) -> Any:
        name, tags = v.get("name"), v.get("tags")
        if (
            name is None
            and tags is None
            and all(
                v.get(key) is None
                for key in ("camera_advisor", "camera_reranker", "camera_view_bundle")
            )
        ):
            raise ValueError("At least one collection setting must be provided")
        return v


# Envelope for GET /collections response
class CollectionListResponse(BaseModel):
    """A response containing a list of collections."""

    collections: list[Collection] = Field(description="The list of collections.")


# Envelope response for -
#  POST /collections
#  GET /collections/{collection_id}
#  PATCH /collections/{collection_id}
class CollectionResponse(BaseModel):
    """A response containing a collection."""

    collection: Collection = Field(description="The collection.")


class CollectionInfoResponse(CollectionResponse):
    """A response containing collection info."""

    total_documents_count: int = Field(
        description="The total number of documents in the collection."
    )


class CollectionInfoListResponse(BaseModel):
    """A response containing list of collections and its info."""

    collections: list[CollectionInfoResponse] = Field(
        description="List of Collections with info."
    )


#
# Document data model -
#  id - identifier for the document
#  content - the text content of the document
#  metadata - a dictionary of metadata about the document
#
# To achieve the desired API experience - only content and metadata required on input,
# id and indexed_at always provided on output.
#


class MimeType(Enum):
    """A list of acceptable format types for uploading files."""

    TEXT = "text/plain"
    PDF = "application/pdf"
    JPEG = "image/jpeg"
    PNG = "image/png"
    MP4 = "video/mp4"
    ZIP = "episode/zip"
    OTHER = "application/octet-stream"


class DocumentUploadBase(BaseModel):
    """A document to be indexed for retrieval.

    Caption metadata convention:
        When ingesting documents with captions, include these metadata keys:
        - ``caption`` (str): The caption text describing the document content.
        - ``caption_model`` (str): The model that generated the caption (e.g. "qwen2.5-vl-7b").
        - ``data_source`` (str): The dataset the document belongs to (e.g. "AV-V2.1_train").

        For collections with caption search, declare these as static MetadataConfig fields
        at collection creation time for efficient Milvus filtering:

        .. code-block:: python

            MetadataConfig(fields=[
                MetadataField(name="caption", dtype=DataType.VARCHAR, max_length=8192),
                MetadataField(name="caption_model", dtype=DataType.VARCHAR, max_length=128),
                MetadataField(name="data_source", dtype=DataType.VARCHAR, max_length=256),
            ])

        Captions can be filtered with the ``like`` operator:
        ``filters={"field": "caption", "operator": "like", "value": "%pedestrian%"}``

        For BM25-ranked keyword search, use the FTS5 caption store via
        the ``/captions/search`` endpoint or the ``CaptionFTSSearchComponent``
        in the query pipeline (requires ``CAPTION_FTS_DB_PATH`` env var).
    """

    id: Optional[DocumentId] = Field(
        description=(
            "The document identifier, at most 255 UTF-8 bytes. Must be a nonempty "
            "URL path segment without slash, backslash, quotes or ASCII control characters, and cannot be "
            "'.' or '..'. Percent-encode the ID when using it in a URL."
        ),
        default=None,
    )
    dataset_id: Optional[str] = Field(
        description="Optional dataset ID to associate this document with a registered dataset's storage config.",
        default=None,
    )
    metadata: Optional[Dict[str, JsonValue]] = Field(
        description="A dictionary of metadata about the document, with at most 42 entries.",
        default=None,
        json_schema_extra={"maxProperties": 42},
    )

    @validator("metadata")
    @classmethod
    def check_metadata_length(cls: Any, value: Any) -> Any:
        reject_upload_identity(value)
        max_entries = 42
        if value and len(value) > max_entries:
            raise ValueError(f"metadata may not have more than {max_entries} entries")
        return value


class ExistenceCheckMode(Enum):
    """Upload ID handling: must replaces existing IDs and fails on lookup errors;
    with_timeout uses the same replacement lookup with a five-second timeout;
    ignore_existing leaves existing IDs unchanged and returns only newly indexed
    documents; skip performs no existence lookup and uses backend write semantics.
    Checks are snapshots, not a concurrent insert-if-absent guarantee. Pyramidal
    uploads replace complete source windows except when ignore_existing skips them.
    """

    # check existence and delete existing documents if exist, do not proceed if anything goes wrong
    MUST_CHECK = "must"
    # check existence and delete existing documents if exist with a timeout, best effort
    CHECK_WITH_TIMEOUT = "with_timeout"
    # check existence and ignore existing documents
    IGNORE_EXISTING = "ignore_existing"
    # do not check existence at all, just go ahead with insert,
    # this might result in duplicated records in the collection,
    # but might be preferred mode with large scale upload.
    SKIP = "skip"


class DocumentUploadJson(DocumentUploadBase):
    content: str = Field(
        description="The content of the document. If this is a file, "
        "it must be base64 encoded. Plain text is limited to 5 MiB of UTF-8 bytes. "
        "For files, the base64-encoded content is limited to 50 MiB. "
        "Use `DocumentUploadUrl` for larger files."
    )
    mime_type: MimeType = Field(description="The mime type of the content")

    @validator("content")
    def empty_content(cls, content: str, values: Dict[str, Any]) -> str:
        if not content:
            raise InputValidationError("Content is empty!")
        return content

    @root_validator(skip_on_failure=True)
    def check_content(cls, values: Dict[str, Any]) -> Dict[str, Any]:
        content = values["content"]
        mime_type = values.get("mime_type")
        if (
            mime_type == MimeType.TEXT
            and len(content.encode("utf-8")) > 5 * 1024 * 1024
        ):
            raise ValueError("Plain text content must not exceed 5 MiB of UTF-8 bytes.")
        elif len(content.encode("utf-8")) > 50 * 1024 * 1024:
            raise ValueError("Encoded content must not exceed 50 MiB.")
        return values


class DocumentUploadEmbedding(DocumentUploadBase):
    embedding: List[float] = Field(description="Precomputed embeddings for document")
    mime_type: Optional[MimeType] = MimeType.OTHER

    @validator("embedding")
    def empty_embedding(cls, embedding: str, values: Dict[str, Any]) -> str:
        if not embedding:
            raise InputValidationError("Embedding is empty!")
        return embedding


class DocumentUploadUrl(DocumentUploadBase):
    url: str = Field(description="URL to use for fetching binary content.")
    mime_type: MimeType = Field(description="The mime type of the content")

    @validator("url")
    def check_url(cls, url: str, values: Dict[str, Any]) -> str:
        try:
            parsed = urlsplit(url)
            if (
                not url
                or any(
                    ord(character) <= 32 or ord(character) == 127 for character in url
                )
                or "\\" in url
                or parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.username is not None
                or parsed.password is not None
                or parsed.fragment
                or "%" in parsed.hostname
                or parsed.port == 0
            ):
                raise ValueError
            parsed.hostname.encode("idna")
        except (ValueError, UnicodeError) as error:
            # Pydantic turns ValueError into a request validation response. Never
            # include the URL: presigned query strings may contain credentials.
            raise ValueError(
                "URL must be an absolute HTTP(S) URL without credentials or fragments."
            ) from error
        return url


class _DocumentResponseBase(DocumentUploadBase):
    """Translate stored metadata at the response boundary, never during upload."""

    dataset_id: Optional[str] = Field(
        default=None,
        description=(
            "Dataset ID associated with this document. Null when the stored "
            "association is missing or is not a non-empty string."
        ),
    )

    @root_validator(pre=True)
    def expose_public_metadata(cls, values: Any) -> Any:
        if not isinstance(values, dict):
            return values
        metadata = values.get("metadata")
        if not isinstance(metadata, dict):
            return values
        # Keep the caller's document intact: asset signing and ranking still use
        # the stored private fields. Older refinement snapshots also pass here.
        public = dict(values)
        dataset_id = metadata.get("_dataset_id")
        if (
            public.get("dataset_id") is None
            and isinstance(dataset_id, str)
            and dataset_id
        ):
            public["dataset_id"] = dataset_id
        public["metadata"] = {
            key: value
            for key, value in metadata.items()
            if not isinstance(key, str) or not key.startswith("_")
        }
        return public

    @validator("metadata")
    @classmethod
    def check_metadata_length(cls: Any, value: Any) -> Any:
        """Stored metadata is not subject to the upload-only entry limit."""
        return value


class Document(_DocumentResponseBase):
    id: str = Field(description="The ID of the document.")
    indexed_at: datetime = Field(
        description="The date and time the document was indexed."
    )
    content: str = Field(description="The content of the document.")
    mime_type: str = Field(description="Format of content.")
    metadata: Optional[
        Dict[
            str,
            Annotated[str, constr(max_length=1024)]
            | int
            | float
            | bool
            | List[MetadataJsonValue]
            | Dict[str, MetadataJsonValue]
            | None,
        ]
    ] = Field(
        description=(
            "Public document metadata, including nested JSON values. Internal "
            "top-level underscore fields are omitted; dataset_id is returned separately."
        ),
        default=None,
    )

    @validator("metadata")
    @classmethod
    def check_metadata_length(cls: Any, value: Any) -> Any:
        """Return stored metadata without applying the upload-only entry limit."""
        return value


# Envelope response for POST /collections/{collection_id}/documents
class DocumentResponse(BaseModel):
    """A response containing a document."""

    documents: list[Document] = Field(description="List of created documents.")
    caption_publication_pending: bool = Field(
        default=False,
        description=(
            "Documents are saved. When true, keyword caption publication is "
            "queued durably and retried automatically; do not re-upload the documents."
        ),
    )


class BulkEmbeddingsIngestResponse(BaseModel):
    """A response for bulk ingested embeddings."""

    ids: List[str] = Field(description="List of ingested uuids")


class BulkEmbeddingsIngestRequest(BaseModel):
    file_url: str = Field(
        description="The Parquet file containing embeddings and metadata"
    )
    embeddings_col: str = Field(
        description="Parquet column containing embedding (as 1D numpy array)."
    )
    id_cols: Optional[List[str]] = Field(
        default=None,
        description="Optional list of columns in parquet file to use for unique row hash. Default is None and will use auto-generate a uuid4.",
    )
    metadata_cols: Optional[List[str]] = Field(
        default=None,
        description="Optional list of columns in parquet file to use for metadata. If not specified, will use all columns except that for embeddings.",
    )
    fillna: bool = Field(
        default=True,
        description="Whether to fill NaN parquet values for metadata columns.",
    )


# Retrieval data model
# Multi modal queries from text, videos or embeddings can be used


class TextQuery(BaseModel):
    """Text input query."""

    text: str = Field(description="The actual text to be tokenised and embedded.")

    @validator("text")
    def text_not_empty(cls: "TextQuery", v: str) -> str:
        if not v:
            raise InputValidationError("`text` field is an empty string!")
        return v


class VideoQuery(BaseModel):
    """Video input query."""

    video: str = Field(
        description="Video input as either: 1) base64 data URI (data:video/<format>;base64,<data>), "
        "2) presigned URL data URI (data:video/<format>;presigned_url,<url>), or 3) raw presigned URL string."
    )

    @validator("video")
    def video_not_empty(cls: "VideoQuery", v: str) -> str:
        if not v:
            raise InputValidationError("`video` field is an empty string!")
        return v


class VideoFramesQuery(BaseModel):
    """Video frames input query for search.

    Use this query type when you have pre-extracted frames from a video
    instead of the full video file. Requires exactly 8 frames.
    """

    video_frames: str = Field(
        description="Video frames input as either: "
        "1) base64 data URI (data:video_frames/<format>;base64,{<frame1_b64>,<frame2_b64>,...,<frame8_b64>}), or "
        "2) presigned URL data URI (data:video_frames/<format>;presigned_url,{<url1>,<url2>,...,<url8>}). "
        "Exactly 8 frames are required. Supported formats: jpeg, jpg, png."
    )

    @validator("video_frames")
    def video_frames_not_empty(cls: "VideoFramesQuery", v: str) -> str:
        if not v:
            raise InputValidationError("`video_frames` field is an empty string!")
        return v

    @validator("video_frames")
    def video_frames_format_valid(cls: "VideoFramesQuery", v: str) -> str:
        if not v.startswith("data:video_frames/"):
            raise InputValidationError(
                "`video_frames` must start with 'data:video_frames/' format. "
                "Expected: data:video_frames/<format>;base64,{...} or "
                "data:video_frames/<format>;presigned_url,{...}"
            )
        return v

    @validator("video_frames")
    def video_frames_count_valid(cls: "VideoFramesQuery", v: str) -> str:
        """Validate format and ensure exactly 8 frames are provided."""
        try:
            normalized, frame_count = validate_video_frames_format(v)
        except ValueError as e:
            raise InputValidationError(str(e))

        if frame_count != 8:
            raise InputValidationError(
                f"`video_frames` requires exactly 8 frames, got {frame_count}"
            )
        return normalized


class ImageQuery(BaseModel):
    """Image input query for C-Radio pipelines.

    Use this query type for image-to-image search with C-Radio microservice.
    Supports base64 data URIs and presigned URLs.
    """

    image: str = Field(
        description="Image input as base64 data URI (data:image/<format>;base64,<data>) "
        "or presigned URL string."
    )

    @validator("image")
    def image_not_empty(cls: "ImageQuery", v: str) -> str:
        if not v:
            raise InputValidationError("`image` field is an empty string!")
        return v


class EpisodeQuery(BaseModel):
    """Episode input query."""

    episode: str = Field(
        description="Episode zip b64 bytes as a utf-8 string to be parsed and embedded."
    )

    @validator("episode")
    def episode_not_empty(cls: "EpisodeQuery", v: str) -> str:
        if not v:
            raise InputValidationError("`episode` field is an empty string!")
        return v


class SessionSegmentDetails(BaseModel):
    """Session Segment Details."""

    session_id: str = Field(description="Session id of the clip.")
    start_timestamp: str = Field(description="Starting timestamp of the clip.")
    end_timestamp: str = Field(description="Ending timestamp of the clip.")
    camera: str = Field(description="Camera sensor file to use.")

    @validator("session_id")
    def session_id_not_empty(cls: "SessionSegmentQuery", v: str) -> str:
        if not v:
            raise InputValidationError("`session_id` field is an empty string!")
        return v

    @validator("start_timestamp")
    def start_timestamp_not_empty(cls: "SessionSegmentQuery", v: str) -> str:
        if not v:
            raise InputValidationError("`start_timestamp` field is an empty string!")
        return v

    @validator("end_timestamp")
    def end_timestamp_not_empty(cls: "SessionSegmentQuery", v: str) -> str:
        if not v:
            raise InputValidationError("`end_timestamp` field is an empty string!")
        return v

    @validator("camera")
    def camera_not_empty(cls: "SessionSegmentQuery", v: str) -> str:
        if not v:
            raise InputValidationError("`camera` field is an empty string!")
        return v


class SessionSegmentQuery(BaseModel):
    """Clip/session segment input query."""

    session_segment: SessionSegmentDetails = Field(
        description="Session Segment details to search."
    )


class SessionFrameDetails(BaseModel):
    """Session Frame Details."""

    session_id: str = Field(description="Session id of the frame.")
    timestamp: str = Field(description="Timestamp of the frame.")
    camera: str = Field(description="Camera sensor file to use.")

    @validator("session_id")
    def session_id_not_empty(cls: "SessionFrameQuery", v: str) -> str:
        if not v:
            raise InputValidationError("`session_id` field is an empty string!")
        return v

    @validator("timestamp")
    def timestamp_not_empty(cls: "SessionFrameQuery", v: str) -> str:
        if not v:
            raise InputValidationError("`timestamp` field is an empty string!")
        return v

    @validator("camera")
    def camera_not_empty(cls: "SessionFrameQuery", v: str) -> str:
        if not v:
            raise InputValidationError("`camera` field is an empty string!")
        return v


class SessionFrameQuery(BaseModel):
    """Session Frame input query."""

    session_frame: SessionFrameDetails = Field(
        description="Session frame details to search."
    )


class EmbeddingQuery(BaseModel):
    """Embedding input query."""

    embedding: Tuple[float, ...] = Field(
        description="Vector to be used as directly. Will bypass embedding step on server-side."
    )

    @validator("embedding", pre=True)
    def reformat_embedding(cls: "EmbeddingQuery", v: Any) -> Tuple[float, ...]:
        """Reformat embedding to flat tuple of floats. Accepts:
        - flat list of numbers or string numbers [0.1, "-0.03", ...]
        - nested list from UI/CSV (one number per row) [[0.1], [-0.03], ...]

        Rejects (with an actionable positional error message):
        - null / None entries (most commonly produced by the UI when the user
          uploads a non-embedding CSV: parseFloat of a string token yields NaN,
          which JSON.stringify renders as null on the wire)
        - non-finite float values (NaN / +-Inf), which would silently break
          downstream similarity math
        """
        if v is None or (hasattr(v, "__len__") and len(v) == 0):
            raise InputValidationError("`embedding` field is an empty tuple!")

        if not isinstance(v, (list, tuple)):
            raise InputValidationError("Embedding must be a sequence of numbers.")

        flattened: List[Any] = []
        for x in v:
            if isinstance(x, (list, tuple)):
                flattened.extend(x)
            else:
                flattened.append(x)

        null_positions = [i for i, x in enumerate(flattened) if x is None]
        if null_positions:
            first = null_positions[0]
            raise InputValidationError(
                f"Embedding contains {len(null_positions)} null value(s) "
                f"(first at position {first}). Ensure your CSV contains only "
                f"floating-point numbers; uploading the results data-frame "
                f"CSV (with header and string columns) is not supported as "
                f"an embedding input."
            )

        try:
            converted = [float(y) for y in flattened]
        except (TypeError, ValueError) as e:
            raise InputValidationError(
                f"Embedding must be a sequence of numbers ({e}). Ensure your "
                f"CSV contains only floating-point numbers."
            ) from e

        non_finite_positions = [
            i for i, x in enumerate(converted) if not math.isfinite(x)
        ]
        if non_finite_positions:
            first = non_finite_positions[0]
            raise InputValidationError(
                f"Embedding contains {len(non_finite_positions)} non-finite "
                f"value(s) (NaN / Inf, first at position {first}). Ensure "
                f"your CSV contains only finite floating-point numbers."
            )

        return tuple(converted)

    @validator("embedding")
    def embedding_size(
        cls: "EmbeddingQuery", v: Tuple[float, ...]
    ) -> Tuple[float, ...]:
        if not v:
            raise InputValidationError("`embedding` field is an empty tuple!")
        return v


QueryType = Union[
    TextQuery,
    VideoQuery,
    VideoFramesQuery,
    ImageQuery,
    EpisodeQuery,
    SessionSegmentQuery,
    SessionFrameQuery,
    EmbeddingQuery,
    List[
        Union[
            TextQuery,
            VideoQuery,
            VideoFramesQuery,
            ImageQuery,
            EpisodeQuery,
            SessionSegmentQuery,
            SessionFrameQuery,
            EmbeddingQuery,
        ]
    ],
]


class SearchRequest(BaseModel):
    """A request to search for documents in a collection."""

    camera_min_weight: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Minimum positive camera priority eligible for this multicamera search. Zero preserves the collection policy. Unavailable advice retains unweighted retrieval.",
    )

    @validator("camera_min_weight", pre=True)
    def valid_camera_min_weight(cls, value):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError("camera_min_weight must be a finite number in [0,1].")
        return value

    camera_guidance: Optional[str] = Field(
        default=None,
        max_length=4000,
        description=(
            "Per-search camera intent for multicamera collections, such as the "
            "intended viewpoint or relative priorities. Does not change the "
            "collection schema or the query embedded for retrieval."
        ),
    )
    camera_weights: Optional[Dict[str, float]] = Field(
        default=None,
        description=(
            "Optional explicit camera priorities for this multicamera search. "
            "Values must be finite numbers in [0,1], with at least one positive "
            "weight. Unspecified configured views receive zero. Overrides the advisor."
        ),
    )

    @validator("camera_weights", pre=True)
    def valid_camera_weights(cls, value):
        if value is None:
            return None
        if not isinstance(value, dict) or not 1 <= len(value) <= 64:
            raise ValueError("Provide weights for 1 to 64 configured cameras.")
        for name, weight in value.items():
            if (
                not isinstance(name, str)
                or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", name)
                or isinstance(weight, bool)
                or not isinstance(weight, (int, float))
                or not math.isfinite(weight)
                or not 0 <= weight <= 1
            ):
                raise ValueError(
                    "Camera weights must map configured names to finite numbers in [0,1]."
                )
        if not any(value.values()):
            raise ValueError("At least one camera weight must be positive.")
        return value

    @validator("camera_guidance")
    def normalize_camera_guidance(cls, value):
        return (value.strip() or None) if value is not None else None

    query: Optional[QueryType] = Field(
        default=None,
        description="The search query to embed and match against indexed documents. "
        "Optional when caption_query is provided for caption-only search. "
        "Supported query types: "
        "(1) `TextQuery` - text strings embedded via pipeline's text encoder; "
        "(2) `VideoQuery` - video content as base64 or presigned URL, embedded via video encoder; "
        "(3) `VideoFramesQuery` - 8 pre-extracted video frames as base64 or presigned URLs, "
        "format: data:video_frames/<format>;base64,{...} or data:video_frames/<format>;presigned_url,{...}; "
        "(4) `ImageQuery` - image content as base64 data URI or presigned URL for C-Radio pipelines; "
        "(5) `EmbeddingQuery` - pre-computed embedding vectors; "
        "(6) Batch queries : pass a list of any query types above for multi-query search. ",
    )
    top_k: int = Field(
        default=10,
        ge=1,
        le=16_000,
        description="The number of nearest neighbor results to return (default: 10, min: 1, max: 16,000). Higher values increase latency and memory usage.",
    )
    reconstruct: bool = Field(
        default=False, description="Whether to return the document embedding."
    )
    search_params: Dict[str, Any] = Field(
        default={},
        description='Index specific search params, for example {"nprobe": 32} for IVF indices',
    )
    filters: Union[Dict[str, Any], str] = Field(
        default={},
        description=(
            "Metadata filters to narrow search results (default: no filters). "
            "Supports two formats: (1) String - raw Milvus boolean expression using EBNF syntax "
            "(e.g., 'session_id == \"abc123\"' or 'score > 0.5 and timestamp < 1000'); "
            "(2) Dict - structured filter object with 'field', 'operator', 'value' keys "
            "(e.g., {'field': 'session_id', 'operator': '==', 'value': 'abc'}). "
            "Supports complex expressions with AND, OR, NOT operators. "
            "Supports operators: ==, !=, >, >=, <, <=, in, not in. "
            "See https://milvus.io/docs/boolean.md for complete syntax reference."
        ),
    )
    generate_asset_url: Optional[bool] = Field(
        default=True,
        description="Whether to generate presigned URLs for document assets (default: true). When enabled, uses the collection's 'storage-template' tag to construct S3 URLs from document metadata. Generated presigned URLs are valid for 3600 seconds.",
    )
    annotation_labels: Optional[Tuple[str, ...]] = Field(
        default=(),
        description="Optional collection-scoped annotation labels to filter search results.",
    )
    exclude_annotation_labels: Optional[Tuple[str, ...]] = Field(
        default=(),
        description="Optional collection-scoped annotation labels to exclude from search results.",
    )
    project_source: Optional[Tuple[str, ...]] = Field(
        default=(),
        description="Optional list of project IDs to scope annotation label filtering. When set, only annotations belonging to these projects are considered. Mirrors SIL project_source behavior.",
    )
    clf: Dict[str, Any] = Field(
        default={},
        description="Binary linear classifier weights to filter retrieved results: "
        '{"weights": {"coef": [[...]], "intercept": [...]}}. Serialized models are unsupported.',
    )
    caption_query: Optional[str] = Field(
        default=None,
        description="Caption keyword search query. Filters results to only include documents "
        "whose indexed captions match this keyword query. Uses PostgreSQL full-text "
        "search. Supports phrase matching with quotes. "
        "When combined with a vector query, captions filter vector results for "
        "`original` and `primary_score`; `rrf` unions caption candidates before fusion.",
    )
    caption_semantic_query: Optional[str] = Field(
        default=None,
        description="Semantic caption search query. Embeds the query text via the Caption "
        "Embedding microservice and searches caption embedding ANN matches. When combined "
        "with a vector query, semantic captions filter vector results for "
        "`original` and `primary_score`; `rrf` unions caption candidates before fusion.",
    )
    rank_mode: Literal["primary_score", "rrf", "original"] = Field(
        default="original",
        description=(
            "Final ranking mode. `original` is the default and preserves the "
            "existing pipeline order. `primary_score` sorts by the first "
            "available score in a fixed priority order. "
            "`rrf` applies reciprocal-rank fusion over active score signals such "
            "as text/vector similarity, caption keyword score, semantic caption "
            "similarity, and classifier score. When captions are combined with "
            "a vector query, `original` and `primary_score` use intersection; "
            "`rrf` uses union."
        ),
    )
    auto_rewrite: Optional[bool] = Field(
        default=None,
        description="When true, expand caption_query into semantically related variants "
        "using the configured Cosmos Reason microservice. Explicit caption_extra_queries take precedence.",
    )
    caption_extra_queries: Optional[List[str]] = Field(
        default=None,
        description="Additional caption query variants unioned with caption_query results. "
        "When supplied, these take precedence over auto_rewrite.",
    )
    classifier_label: Optional[str] = Field(
        default=None,
        description="Label of a trained classifier to score and filter results with.",
    )
    probability_expression: Optional[str] = Field(
        default=None,
        description="Filter expression over classifier probability p, e.g. 'p > 0.9' or '0.3 < p < 0.7'. Requires classifier_label.",
    )

    @validator("clf", pre=True)
    def validate_clf(cls: Any, value: Any) -> Any:
        if value == {}:
            return value
        try:
            validate_classifier_weights(value)
        except ClassifierInputError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        return value

    @validator("filters")
    def validate_filters(cls: Any, v: Any) -> Any:
        return validate_search_filter(v)

    @root_validator(pre=True)
    def reject_inline_event_rerank(cls, values):
        if "event_rerank" in values:
            raise ValueError(
                "event_rerank has moved to POST /collections/{id}/refinements; "
                'submit context_id, intent and method="event_rerank" after search.'
            )
        return values

    @root_validator(skip_on_failure=True)
    def require_query_or_caption(cls: Any, values: Dict[str, Any]) -> Dict[str, Any]:
        """At least one of `query` or `caption_query` must be provided.

        Without this guard, a `None` query propagates into the embedder
        and crashes deep in the pipeline with an opaque error.
        """
        caption_semantic_query = values.get("caption_semantic_query")
        if caption_semantic_query is not None:
            if not str(caption_semantic_query).strip():
                raise ValueError("caption_semantic_query cannot be empty.")
            if values.get("top_k", 10) > 1000:
                raise ValueError("caption_semantic_query supports top_k <= 1000.")

        if (
            not values.get("query")
            and not values.get("caption_query")
            and caption_semantic_query is None
        ):
            raise ValueError(
                "SearchRequest must include `query`, `caption_query`, or "
                "`caption_semantic_query`."
            )
        return values


class TopKSearch(BaseModel):
    """Search for nearest neighbors to query."""

    nb_neighbors: int = Field(
        ge=1, le=16_000, description="Number of nearest neighbors (1 to 16000)."
    )
    search_params: Dict[str, Any] = Field(
        default={},
        description='Index specific search params, for example {"nprobe": 32} for IVF indices',
    )
    filters: Union[Dict[str, Any], str] = Field(
        default={},
        description=(
            "Metadata filters to narrow search results (default: no filters). "
            "Supports two formats: (1) String - raw Milvus boolean expression using EBNF syntax "
            "(e.g., 'session_id == \"abc123\"' or 'score > 0.5 and timestamp < 1000'); "
            "(2) Dict - structured filter object with 'field', 'operator', 'value' keys "
            "(e.g., {'field': 'session_id', 'operator': '==', 'value': 'abc'}). "
            "Supports complex expressions with AND, OR, NOT operators. "
            "Supports operators: ==, !=, >, >=, <, <=, in, not in. "
            "Filters are applied during vector search for optimal performance. "
            "See https://milvus.io/docs/boolean.md or https://docs.haystack.deepset.ai/docs/metadata-filtering for complete syntax reference."
        ),
    )
    reconstruct: bool = Field(
        default=False, description="Whether to return the document embedding."
    )

    @validator("filters")
    def validate_filters(cls: Any, v: Any) -> Any:
        return validate_search_filter(v)

    class Config:
        frozen = True
        json_schema_extra = {
            "example": {
                "nb_neighbors": 8,
                "search_params": {"range_filter": 0.0},
                "filters": {},
                "reconstruct": False,
            }
        }


class RadiusSearch(BaseModel):
    """Retrieve data above minimum similarity metric to queries."""

    min_similarity: float = Field(
        description="Minimum similarity of nearest neighbors. N.B. cosine similarity is between -1 and +1, where +1 is most similar."
    )
    search_params: Dict[str, Any] = Field(
        default={},
        description='Index specific search params, for example {"nprobe": 32} for IVF indices',
    )
    filters: Dict[str, Any] = Field(
        default={},
        description=(
            "Metadata filters to narrow search results (default: no filters). "
            "Supports two formats: (1) String - raw Milvus boolean expression using EBNF syntax "
            "(e.g., 'session_id == \"abc123\"' or 'score > 0.5 and timestamp < 1000'); "
            "(2) Dict - structured filter object with 'field', 'operator', 'value' keys "
            "(e.g., {'field': 'session_id', 'operator': '==', 'value': 'abc'}). "
            "Supports complex expressions with AND, OR, NOT operators. "
            "Supports operators: ==, !=, >, >=, <, <=, in, not in. "
            "See https://milvus.io/docs/boolean.md for complete syntax reference."
        ),
    )
    reconstruct: bool = Field(
        default=False, description="Whether to return the document embedding."
    )

    @validator("filters")
    def validate_filters(cls: Any, v: Any) -> Any:
        return validate_search_filter(v)

    class Config:
        frozen = True


class RetrievalQuery(BaseModel):
    """Query data model for retrieval engine."""

    collections: Tuple[str, ...] = Field(
        description="Unique names of collections to be queried."
    )
    query: QueryType = Field(
        description="Either a `TextQuery` or `VideoQuery` or `EmbeddingQuery` or a batch of these."
    )
    params: Union[TopKSearch, RadiusSearch] = Field(
        description="Either `TopKSearch` or `RadiusSearch`."
    )
    payload_keys: Optional[Tuple[str, ...]] = Field(
        default=(), description="Additional payload data requested."
    )
    generate_asset_url: Optional[bool] = Field(
        default=True,
        description="Whether to generate presigned URLs for document assets (default: true). When enabled, uses the collection's 'storage-template' tag to construct S3 URLs from document metadata. Generated presigned URLs are valid for 3600 seconds.",
    )
    rerank: Optional[bool] = Field(
        default=True,
        description="Whether to rerank results across all collections by similarity score (default: true). When enabled, results from all collections are sorted together in descending order by score (highest first). Only works if all queried collections use the same pipeline type.",
    )

    @validator("query")
    def nonempty_query(cls, value):
        if isinstance(value, list) and not value:
            raise ValueError("At least one retrieval query is required.")
        return value

    class Config:
        frozen = True


class RetrievedCameraView(_DocumentResponseBase):
    """One source view attached to a parent result, without recursive groups."""

    id: str
    camera_view: str
    asset_url: Optional[str] = None
    mime_type: str = "video/mp4"
    metadata: Dict[str, JsonValue] = Field(default_factory=dict)
    score: Optional[float] = None
    time_offset_seconds: Optional[float] = None


class RetrievedDocument(_DocumentResponseBase):
    collection_id: str = Field(description="The ID of the collection.")
    asset_url: Optional[str] = Field(
        description="The URL of the asset associated with the document."
    )
    score: Optional[float] = Field(
        default=None,
        description=(
            "Similarity score for this retrieved document, indicating relevance to the query. "
            "Uses cosine similarity metric with range from -1.0 (opposite/dissimilar) to +1.0 (identical/most similar). "
            "Higher scores indicate better matches. Typical relevant results have scores > 0.5. "
            "Results are automatically sorted in descending order (highest scores first). "
        ),
    )
    content: str = Field(description="The content of the retrieved document")
    id: str = Field(description="The ID of the source document.")
    mime_type: str = Field(description="The original format of the source document")
    metadata: Optional[
        Dict[
            str,
            Annotated[str, constr(max_length=1024)]
            | int
            | float
            | bool
            | List[MetadataJsonValue]
            | Dict[str, MetadataJsonValue]
            | None,
        ]
    ] = Field(
        description=(
            "Public source metadata, including nested JSON values. Internal "
            "top-level underscore fields are omitted; dataset_id is returned separately."
        ),
        default=None,
    )
    caption_score: Optional[float] = Field(
        default=None,
        description=(
            "Caption keyword relevance score from the caption full-text index (BM25, "
            "normalized so higher = better). Populated only when a caption_query matched "
            "this document; null otherwise."
        ),
    )
    embedding: Optional[List[float]] = Field(
        default=None,
        description="Optional reconstructed embedding vector.",
    )
    parent_clip_id: Optional[str] = Field(
        default=None, description="Shared clip identity; Top K counts these parents."
    )
    camera_views: List[RetrievedCameraView] = Field(
        default_factory=list,
        description="Relevant sibling views belonging to this parent.",
    )
    camera_time_alignment: Optional[str] = None
    omitted_camera_views: List[str] = Field(default_factory=list)
    other_camera_views: List[RetrievedCameraView] = Field(
        default_factory=list,
        description="Eligible views omitted from refinement; preview only.",
    )
    camera_selection_rationale: Optional[str] = None
    camera_coverage_gaps: List[str] = Field(default_factory=list)

    @validator("metadata")
    @classmethod
    def check_metadata_length(cls: Any, value: Any) -> Any:
        """Return stored metadata without applying the upload-only entry limit."""
        return value

    def __lt__(self, other):
        if self.score is None:
            return True
        if other.score is None:
            return False
        return self.score < other.score


# Envelope for POST /search response
class SearchResponse(BaseModel):
    """Immediate fast-search results and their optional reusable context."""

    camera_advice: Optional[CameraAdvice] = Field(
        default=None,
        description="Camera priorities and rationale for this search, including advisor availability.",
    )
    retrievals: list[RetrievedDocument] = Field(
        description="List of retrieved documents returned from the search, sorted by similarity score in descending order "
    )
    refinement_context: Optional[RefinementContext] = Field(
        default=None,
        description=(
            "Reusable reference to the frozen ordered prefix of fast candidates. "
            "Its input_count can be smaller than the returned retrieval count when "
            "the server-side refinement cap applies. It is null when no refinable "
            "context was created."
        ),
    )


class RefinementSearchResponse(BaseModel):
    """The frozen fast candidate set in final refinement order."""

    retrievals: List[RetrievedDocument] = Field(
        ...,
        description=(
            "The exact fast-search candidate set sorted by refinement output_rank. "
            "Each document's score remains its original coarse-search score and is "
            "therefore not the ordering key for this response."
        ),
    )
    refinement: RefinementResultSummary

    @root_validator(skip_on_failure=True)
    def validate_retrieval_order_and_identity(cls, values):
        retrievals: List[RetrievedDocument] = values.get("retrievals") or []
        refinement: Optional[RefinementResultSummary] = values.get("refinement")
        if refinement is None:
            return values

        if len(retrievals) != refinement.input_count:
            raise ValueError(
                "Refined retrieval count must equal refinement input_count."
            )

        expected_order = [
            item.document_id
            for item in sorted(
                refinement.ranking,
                key=lambda item: item.output_rank,
            )
        ]
        actual_order = [document.id for document in retrievals]
        if actual_order != expected_order:
            raise ValueError(
                "Retrievals must contain the frozen candidate IDs in output rank order."
            )

        ranking_by_document = {item.document_id: item for item in refinement.ranking}
        if any(
            document.collection_id != refinement.collection_id
            for document in retrievals
        ):
            raise ValueError(
                "Every refined retrieval must belong to the refinement collection."
            )
        if any(
            document.score != ranking_by_document[document.id].coarse_score
            for document in retrievals
        ):
            raise ValueError(
                "RetrievedDocument.score must remain the original coarse search score."
            )
        return values


def validate_uuid4(value: str) -> str:
    try:
        UUID(value, version=4)
        return value
    except ValueError:
        raise HTTPException(
            status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
            detail=(f"Invalid UUID4: {value}"),
        )


def validate_cameras_list(value: str) -> str:
    if value == "include_fe_if_rwd":
        return value
    cameras = value.split(",")
    for camera in cameras:
        if camera not in SUPPORTED_CAMERAS:
            raise HTTPException(
                status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
                detail=(
                    f"Invalid camera entry: {camera}, Supported cameras {SUPPORTED_CAMERAS}"
                ),
            )
    return value


def validate_search_filter(value: Any) -> Union[Dict[str, Any], str]:
    if not value:
        return value
    required_field = os.getenv("REQUIRED_FILTER_FIELD")
    if not required_field:
        return value
    if isinstance(value, str):
        # for string field, for example raw filter like `f_1 == "v_1" or f_2 == "v_2"`,
        # not easy to check them correctly, for now only checking if required_field is in the string,
        # which is not accurate.
        if "required_field" not in value:
            raise HTTPException(
                status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
                detail=f"Invalid filter, must include field {required_field}: {value}",
            )
        return value
    else:
        if not is_field_included(value, required_field):
            raise HTTPException(
                status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
                detail=f"Invalid filter, must include field {required_field}: {value}",
            )
        return value


def is_field_included(filters: Dict[str, Any], required_field: str) -> bool:
    """
    Checks if certain field is included, useful to validators trying to ensure that
    certain field has to be included for performance reasons.
    """
    if "conditions" in filters:
        operator = filters["operator"]
        conditions = filters["conditions"]
        if operator == "NOT":
            return False
        elif operator == "AND":
            return any(
                [
                    is_field_included(condition, required_field)
                    for condition in conditions
                ]
            )
        elif operator == "OR":
            return all(
                [
                    is_field_included(condition, required_field)
                    for condition in conditions
                ]
            )
        else:
            raise HTTPException(
                status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
                detail=f"Unknown operator for condition clause: '{operator}'",
            )
    else:
        field_name = filters["field"].lower()
        if field_name.startswith("meta."):
            field_name = field_name[5:]
        return required_field.lower() == field_name and filters["operator"].lower() in [
            "==",
            "in",
        ]


# Define the Status Enum
class BackfillStatus(str, Enum):
    PENDING = "PENDING"
    CREATED = "CREATED"
    RUNNING = "RUNNING"
    FAILED = "FAILED"
    FINISHED = "FINISHED"
    DELETED = "DELETED"
    LAUNCH_FAILED = "LAUNCH_FAILED"


class BackfillQueueBase(BaseModel):
    id: str = Field(default_factory=uuid_factory)
    name: str = Field(description="Name of the backfill request.")
    user_email: str = Field(description="User Email who requested backfill.")
    collection_id: str = Field(description="Collection ID of the embedding.")
    pipeline: str = Field(description="The pipeline of the collection.")
    status: str = Field(default=BackfillStatus.PENDING)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)


class BackfillQueue(BackfillQueueBase):
    """Non-persistent model for backfill queue."""

    session_ids: List[str] = Field(
        description="Sessions List",
        default=None,
    )
    cameras: str = Field(description="Comma-separated Cameras.")
    workflow_name: str = Field(description="Maglev workflow name.")
    details: str = Field(description="Any additional details.", default="")

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.workflow_name = f"av-irs-backfill-{maglev_config.env}-{self.id}"


class BackfillQueueRequest(BaseModel):
    """A request to launch backfill indexing workflows."""

    name: str = Field(description="Name of the backfill request.")
    sessions: Set[str] = Field(description="List of sessions to backfill index for.")
    collection_id: str = Field(
        description="The id of the milvus collection to upload data to."
    )

    @validator("sessions")
    def validate_sessions_list(cls: Any, v: Any) -> Any:
        if not v:
            raise InputValidationError("Sessions list cannot be empty.")
        return v

    @validator("sessions", each_item=True)
    def validate_list_of_uuids(cls: Any, v: Any) -> Any:
        return validate_uuid4(v)

    @validator("collection_id", pre=True, always=True)
    def validate_individual_uuids(cls: Any, v: Any) -> Any:
        if v is not None:
            return validate_uuid4(v)
        return v


class BackfillQueueResponse(BackfillQueueBase):
    workflow_link: str = Field(description="Link to the maglev workflow.", default="")


# Envelope for GET /backfills/{id} response
# Should derive from BackfillQueue, but session_ids field misbehaves in that case.
class BackfillQueueDetailsResponse(BackfillQueueBase):
    session_ids: List[str] = Field(
        description="Sessions List",
        default=None,
    )
    cameras: str = Field(description="Comma-separated Cameras.")
    workflow_name: str = Field(description="Maglev workflow name.")
    details: str = Field(description="Any additional details.", default="")

    queue: int = Field(description="Number in the queue to launch workflow")
    workflow_link: str = Field(description="Link to the maglev workflow.", default="")

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.workflow_name = f"av-irs-backfill-{maglev_config.env}-{self.id}"


# Envelope for GET /backfills response
class BackfillQueueListResponse(BaseModel):
    backfills: list[BackfillQueueResponse] = Field(description="The list of backfills.")


class ItemList(BaseModel):
    items: list


class Pipeline(BaseModel):
    id: str = Field(description="The name of the pipeline.")
    enabled: bool = Field(description="Whether or not the pipeline is enabled.")
    missing: List[str] = Field(
        description="Missing environmental variables needed to enable the pipeline.",
    )

    # lowkey don't know if we need to show config to the user???
    # Is it giving the user too much unnecessary information?
    config: JsonValue = Field(
        description="The JSON components and configuration used to set up the pipeline"
    )


class PipelineMode(Enum):
    INDEX = "index"
    QUERY = "query"


class PipelinesResponse(BaseModel):
    """A list of all of the pipelines for the microservice."""

    pipelines: list[Pipeline] = Field(description="List of pipelines.")


class DeleteResponse(BaseModel):
    message: str = Field(default="Resource deleted successfully.")
    id: Optional[str] = Field(
        default=None, description="The ID of the deleted resource."
    )
    deleted_at: Optional[datetime] = Field(
        default=None, description="The timestamp when the resource was deleted."
    )

    class Config:
        json_schema_extra = {
            "example": {
                "message": "Resource deleted successfully.",
                "id": "12345",
                "deleted_at": "2023-04-01T14:30:00Z",
            }
        }


class LabelledDocuments(BaseModel):
    """Labelled documents."""

    collection_name: str = Field(description="Name of collection")
    labelled_documents: Dict[str, bool] = Field(
        description="Labelled document IDs in collection, where "
        "`True` is a good retrieval, `False` is a bad retrieval"
    )

    class Config:
        frozen = True


class SearchRefinementMode(Enum):
    LINEAR_PROBE = "linear_probe"
    LINEAR_CLASSIFIER = "linear_classifier"


class SearchRefinementRequest(BaseModel):
    model_type: SearchRefinementMode = Field(
        description="""Choose a model to train for search refinement.""",
        default=SearchRefinementMode.LINEAR_PROBE,
    )
    grounding_queries: List[TextQuery | VideoQuery | EpisodeQuery | EmbeddingQuery] = (
        Field(
            description="Grounding queries: linear_probe requires at least one; linear_classifier may use an empty list.",
        )
    )
    labels: List[LabelledDocuments] = Field(
        description="""List of selected labelled data."""
    )

    regularization_strength: float = Field(
        default=0.05,
        description="""How close the learned probe embedding should be to the anchor. Only valid for
                    linear probe.""",
    )

    @root_validator(skip_on_failure=True)
    def require_probe_grounding(cls, values):
        if values.get("model_type") == SearchRefinementMode.LINEAR_PROBE:
            if not values.get("grounding_queries"):
                raise ValueError(
                    "Linear probe training requires at least one grounding query."
                )
            labels = [
                label
                for collection in values.get("labels", [])
                for label in collection.labelled_documents.values()
            ]
            if sum(labels) < 2 or len(labels) - sum(labels) < 2:
                raise ValueError(
                    "Linear probe training requires at least 2 positive and 2 negative labelled documents."
                )
        return values

    @validator("labels")
    def empty_labels(
        cls: "SearchRefinementRequest", v: List[LabelledDocuments]
    ) -> List[LabelledDocuments]:
        if not v:
            raise InputValidationError("Empty labels!")
        return v

    @validator("regularization_strength")
    def negative_regularization_strength(
        cls: "SearchRefinementRequest", v: float
    ) -> float:
        if v < 0:
            raise InputValidationError("regularization_strength must be >= 0.")
        return v

    @validator("labels")
    def non_unique_collections(
        cls: "SearchRefinementRequest", v: List[LabelledDocuments]
    ) -> List[LabelledDocuments]:
        unique_names = set(labelled_docs.collection_name for labelled_docs in v)
        if len(unique_names) != len(v):
            raise InputValidationError("Non-unique collection names in `labels`!")
        return v


class LinearProbeRequest(BaseModel):
    grounding_queries: List[TextQuery | VideoQuery | EpisodeQuery | EmbeddingQuery] = (
        Field(
            description="Linear probe grounding queries.",
        )
    )
    labels: List[LabelledDocuments] = Field(
        description="""List of selected labelled data."""
    )

    regularization_strength: float = Field(
        default=0.05,
        description="""How close the learned probe embedding should be to the anchor.""",
    )

    @validator("labels")
    def empty_labels(
        cls: "LinearProbeRequest", v: List[LabelledDocuments]
    ) -> List[LabelledDocuments]:
        if not v:
            raise InputValidationError("Empty labels!")
        return v

    @validator("regularization_strength")
    def negative_regularization_strength(cls: "LinearProbeRequest", v: float) -> float:
        if v < 0:
            raise InputValidationError("regularization_strength must be >= 0.")
        return v

    @validator("labels")
    def non_unique_collections(
        cls: "LinearProbeRequest", v: List[LabelledDocuments]
    ) -> List[LabelledDocuments]:
        unique_names = set(labelled_docs.collection_name for labelled_docs in v)
        if len(unique_names) != len(v):
            raise InputValidationError("Non-unique collection names in `labels`!")
        return v


class LinearProbeResponse(BaseModel):
    queries: List[EmbeddingQuery] = Field(
        description="Learnt embedding queries from linear probe training",
    )


class LinearClassifierBase(BaseModel):
    coef: List[List[float]] = Field(
        description="Coefs of a learned linear classifier",
    )
    intercept: List[float] = Field(
        description="Intercept/bias term of a learned linear classifier.",
    )


class LinearClassifierResponse(BaseModel):
    weights: LinearClassifierBase = Field(description="Coefficients and intercept")
    model: str = Field(
        default="",
        description="Deprecated. Classifier filtering uses weights instead of serialized models.",
    )


class IngestRequest(BaseModel):
    """Ingest request for bulk ingestion."""

    collection_id: str = Field(description="The ID of the collection to ingest into.")
    filename: str = Field(description="The name of the file to ingest.")


class IngestStatusEnum(enum.Enum):
    UPLOADING = "UPLOADING"
    UPLOADED = "UPLOADED"
    INGESTING = "INGESTING"
    PROCESSING = "PROCESSING"
    FAILED = "FAILED"
    COMPLETED = "COMPLETED"
    UNKNOWN = "UNKNOWN"


class IngestProcessBase(BaseModel):
    pass


class StoredIngestProcess(IngestProcessBase):
    """Non-persistent ingest process model."""

    id: str = Field(default_factory=lambda: str(uuid_factory()))
    collection_id: str = Field(
        description="The collection the file is ingested into.",
    )
    filename: str = Field(description="The name of the file to ingest.")
    status: IngestStatusEnum = Field(description="The status of the ingest process.")
    job_id: str = Field(
        description="The job ID of the ingest process.",
        default=None,
    )


class EpisodeLookup(BaseModel):
    """Non-persistent embedding lookup model."""

    id: str = Field(default_factory=lambda: str(uuid_factory()))
    embedding: bytes = Field(description="Serialized numpy embedding of an episode.")
    content: str = Field(default="", description="Optional base64 encoded episode.")
    session_id: str = Field(description="Session UUID.")
    collection_id: str = Field(description="Collection ID of the embedding.")
    keystone_timestamp: int = Field(description="Episode's keystone timestamp.")


class EpisodeLookupAddRequest(BaseModel):
    """Episode lookup add request body."""

    id: Optional[str] = Field(description="Unique identifier.")
    embedding: Optional[List[float]] = Field(description="Embedding of an episode.")
    content: Optional[str] = Field(
        default="", description="Optional base64 encoded episode."
    )
    session_id: str = Field(description="Session UUID.")
    collection_id: str = Field(description="Collection ID of the embedding.")
    keystone_timestamp: int = Field(description="Episode's keystone timestamp.")


class EpisodeLookupAddResponse(BaseModel):
    message: str = Field(description="Response message.")
    inserted_rows: int = Field(description="Number of inserted rows.")
    skipped_rows: int = Field(description="Number of skipped rows.")


class EpisodeLookupGetResponse(BaseModel):
    embedding_query: EmbeddingQuery = Field(
        description="Embedding query of the closest match."
    )
    matched_timestamp: int = Field(
        description="Keystone timestamp of the closest match."
    )


# Bulk insert (v1).
class InsertDataRequest(BaseModel):
    """Import complete records or update existing metadata from S3 Parquet."""

    mode: Literal["insert", "metadata_update"] = Field(
        default="insert",
        description="Bulk insert by default; metadata_update preserves existing vectors.",
    )
    batch_size: int = Field(default=250, ge=1, le=1000)
    dry_run: bool = Field(
        default=False, description="Validate metadata updates without writing."
    )

    collection_name: str = Field(
        ..., description="Target vector collection (ID or name)."
    )
    parquet_paths: List[str] = Field(
        ...,
        min_length=1,
        description='Parquet files to import (e.g. ["s3://bucket/file.parquet"]).',
    )
    access_key: Optional[str] = Field(
        None, description="Access key for the file storage (e.g., S3 access key ID)."
    )
    secret_key: Optional[str] = Field(
        None,
        description="Secret key for the file storage (e.g., S3 secret access key).",
    )
    endpoint_url: Optional[HttpUrl] = Field(
        None,
        description="Endpoint URL for S3-compatible storage (e.g., MinIO).",
    )

    @root_validator(skip_on_failure=True)
    def validate_mode_options(cls, values):
        if values.get("mode") == "metadata_update":
            paths = values.get("parquet_paths", [])
            if len(paths) != 1 or not re.fullmatch(r"s3://[^/]+/.+", paths[0]):
                raise ValueError(
                    "metadata_update requires exactly one S3 Parquet path per job."
                )
        elif values.get("dry_run") or values.get("batch_size") != 250:
            raise ValueError(
                "dry_run and custom batch_size require mode=metadata_update."
            )
        return values


class InsertDataResponse(BaseModel):
    """Response model after successfully submitting a bulk insert job."""

    status: str = Field(
        ..., example="accepted", description="Status of the job submission."
    )
    message: str = Field(
        ...,
        example="Bulk data insertion job accepted and started.",
        description="User-friendly message.",
    )
    job_id: str = Field(
        ...,
        example="12345",
        description="The first import job ID or UUID metadata-update job ID.",
    )
    job_ids: List[str] = Field(
        default_factory=list,
        description="All submitted job IDs, one per file in request order.",
    )


class MetadataJobResponse(BaseModel):
    job_id: str
    collection_id: str
    status: Literal[
        "queued", "validating", "updating", "succeeded", "failed", "interrupted"
    ]
    artifact_sha256: str
    batch_size: int
    dry_run: bool
    total_rows: int
    validated_rows: int
    completed_rows: int
    attempts: int
    retries: int
    error: str | None
    created_at: datetime
    updated_at: datetime


# Insert JobStatusResponse definition before JobDetail
class JobStatusResponse(BaseModel):
    """Response model for querying the status of a specific job."""

    job_id: str = Field(
        ..., example="12345", description="The unique ID of the bulk insert job."
    )
    status: str = Field(
        ..., example="completed", description="Current status of the job."
    )
    details: str = Field(
        ..., description="Additional details or failure reason, if any."
    )
    progress: Optional[int] = Field(
        None, example=100, description="Percentage progress of the job, if available."
    )
    collection_name: Optional[str] = Field(
        None, description="The target collection name."
    )


class JobDetail(JobStatusResponse):
    """Detailed information about a single bulk insert task retrieved from Milvus."""

    row_count: Optional[int] = Field(None, description="Number of rows imported.")
    create_time_utc: Optional[int] = Field(
        None, description="Task creation timestamp (UTC milliseconds)."
    )
    last_update_time_utc: Optional[int] = Field(
        None, description="Task last update timestamp (UTC milliseconds)."
    )
    parquet_paths: List[str] = Field(
        [], description="List of parquet files associated with the task."
    )


# ---------------------------------------------------------------------------
# Project data models
# ---------------------------------------------------------------------------


class DatasetBase(BaseModel):
    """Base model for a dataset defining storage configuration."""

    name: str = Field(description="A human-readable name for the dataset.")
    storage_secrets: Optional[str] = Field(
        default=None,
        description="Kubernetes secret name (or 'local-env') holding AWS credentials.",
    )
    storage_template: Optional[str] = Field(
        default=None,
        description="S3 URL template with {{field}} placeholders, e.g. s3://bucket/{{clip_id}}.mp4",
    )


class DatasetCreate(DatasetBase):
    """Input model for creating a new dataset."""

    pass


class Dataset(DatasetBase):
    """A registered dataset with storage configuration."""

    id: str = Field(description="The unique ID of the dataset.")
    created_at: datetime = Field(
        description="The date and time the dataset was created."
    )


class DatasetPatch(BaseModel):
    """Input model for partially updating a dataset."""

    name: Optional[str] = Field(default=None, description="New name for the dataset.")
    storage_secrets: Optional[str] = Field(
        default=None, description="Updated storage secrets reference."
    )
    storage_template: Optional[str] = Field(
        default=None, description="Updated storage URL template."
    )

    @root_validator(skip_on_failure=True)
    def check_patch(cls: Any, v: Any) -> Any:
        if (
            v.get("name") is None
            and v.get("storage_secrets") is None
            and v.get("storage_template") is None
        ):
            raise ValueError(
                "At least one of name, storage_secrets, or storage_template must be provided"
            )
        return v


class DatasetResponse(BaseModel):
    """A response containing a single dataset."""

    dataset: Dataset = Field(description="The dataset.")


class DatasetListResponse(BaseModel):
    """A response containing a list of datasets."""

    datasets: List[Dataset] = Field(description="The list of datasets.")


class ProjectBase(BaseModel):
    """Base model for a project grouping multiple collections."""

    name: str = Field(description="A human-readable name for the project.")
    description: Optional[str] = Field(
        default=None,
        description="Optional description of the project's purpose.",
    )
    collection_ids: List[str] = Field(
        default=[],
        description="List of associated collection IDs. Existence is not checked; "
        "deleting a collection does not remove its ID from this project.",
    )
    saved_documents: List[Dict[str, Any]] = Field(
        default=[],
        description="Search result documents saved to this project.",
    )


class ProjectCreate(ProjectBase):
    """Input model for creating a new project."""

    pass


class Project(ProjectBase):
    """A project grouping multiple collections."""

    id: str = Field(description="The unique ID of the project.")
    created_at: datetime = Field(
        description="The date and time the project was created.",
    )

    @validator("id", pre=True)
    def coerce_uuid_to_str(cls: Any, value: Any) -> Any:
        if isinstance(value, UUID):
            return str(value)
        return value


class ProjectPatch(BaseModel):
    """A request to update a project's mutable attributes."""

    name: Optional[str] = Field(
        default=None,
        description="A new name for the project.",
    )
    description: Optional[str] = Field(
        default=None,
        description="A new description for the project.",
    )
    collection_ids: Optional[List[str]] = Field(
        default=None,
        description="Replacement collection IDs. Existence is not checked; "
        "deleting a collection does not remove its ID from this project.",
    )

    saved_documents: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="Replacement list of saved search result documents.",
    )

    @root_validator(skip_on_failure=True)
    def check_patch(cls: Any, v: Any) -> Any:
        name, description, collection_ids, saved_documents = (
            v.get("name"),
            v.get("description"),
            v.get("collection_ids"),
            v.get("saved_documents"),
        )
        if (
            name is None
            and description is None
            and collection_ids is None
            and saved_documents is None
        ):
            raise ValueError(
                "At least one of name, description, collection_ids, or saved_documents must be provided"
            )
        return v


class ProjectResponse(BaseModel):
    """A response containing a single project."""

    project: Project = Field(description="The project.")


class ProjectReadError(BaseModel):
    """A project omitted from a partial listing because its payload is unavailable."""

    project_id: str = Field(description="ID of the unavailable project.")
    code: str = Field(description="Stable error code: project_payload_unavailable.")
    message: str = Field(
        description="Why this project's stored payload is unavailable."
    )


class ProjectUnavailableResponse(BaseModel):
    """A direct read of an unavailable project payload."""

    detail: ProjectReadError


class ProjectListResponse(BaseModel):
    """A response containing a list of projects."""

    projects: List[Project] = Field(description="The list of projects.")
    errors: List[ProjectReadError] = Field(
        default_factory=list,
        description="Unavailable projects omitted from the list; empty when all projects are readable.",
    )


class SaveDocumentsRequest(BaseModel):
    """Request to save search result documents to a project."""

    documents: List[Dict[str, Any]] = Field(
        description="Formatted retrieval documents to append to the project's saved results.",
        min_items=1,
    )


class SaveDocumentsResponse(BaseModel):
    """Response after saving documents to a project."""

    project: "Project" = Field(description="The updated project.")
    saved_count: int = Field(description="Number of documents saved in this request.")
