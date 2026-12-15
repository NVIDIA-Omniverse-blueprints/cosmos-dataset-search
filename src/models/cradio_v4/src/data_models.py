# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Pydantic Data Models for C-RADIO v4 API.

OpenAI-compatible embedding API with extensions for pyramidal image embedding.
"""

import logging
from enum import Enum
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field, field_validator

from .profiles import get_profile

logger = logging.getLogger("cradio.data_models")

# Constants - use expressions for clarity (from SRD)
DEFAULT_MAX_PIXELS = 512 * 512  # Default v4 resolution
MAX_ALLOWED_PIXELS = 2048 * 2048  # Maximum allowed resolution
MIN_PIXELS = 16 * 16  # Minimum (1 patch)
MAX_BATCH_SIZE = 64


class RequestType(str, Enum):
    """Request type for embedding operations.

    - query: Single input only (one image or one text). Supports pyramidal patching for images.
    - bulk_text: Multiple text strings (up to 64).
    - bulk_image: Multiple images (up to 64). All must have same dimensions after preprocessing.
    """

    query = "query"  # Single input only (1 image or 1 text)
    bulk_text = "bulk_text"  # Up to 64 text strings
    bulk_image = "bulk_image"  # Up to 64 images (must be same size)


class EncodingFormat(str, Enum):
    """Embedding encoding format."""

    float_format = "float"
    base64 = "base64"


class AdaptorName(str, Enum):
    """Available adaptors for text/image embedding projection."""

    siglip2 = "siglip2-g"


class EmbeddingsRequest(BaseModel):
    """Request model for creating embeddings."""

    model: str = Field(
        default_factory=lambda: get_profile().model_id, description="Model to use"
    )
    input: Union[str, List[str]] = Field(..., description="Text or image(s) to embed")
    request_type: RequestType = Field(
        default=RequestType.query, description="Request type"
    )
    encoding_format: EncodingFormat = Field(
        default=EncodingFormat.float_format, description="Output format"
    )
    adaptor: Optional[AdaptorName] = Field(
        default=None,
        description="V4 requires the 'siglip2-g' adaptor; omitted selects it automatically.",
    )
    pyramid: Optional[List[List[int]]] = Field(
        default=None,
        description="Pyramid spec [[rows,cols],...] e.g., [[1,1],[3,3],[5,5]] = 35 patches",
    )
    max_pixels: int = Field(
        default_factory=lambda: get_profile().max_pixels,
        ge=MIN_PIXELS,
        le=MAX_ALLOWED_PIXELS,
        description="Maximum pixels per image",
    )

    @field_validator("pyramid")
    @classmethod
    def validate_pyramid(
        cls, v: Optional[List[List[int]]]
    ) -> Optional[List[List[int]]]:
        if v is None:
            return None
        if not isinstance(v, list) or len(v) == 0:
            raise ValueError("Pyramid must be a non-empty list of [rows, cols] pairs")
        total_patches = 0
        for level_idx, level in enumerate(v):
            if not isinstance(level, list) or len(level) != 2:
                raise ValueError(f"Pyramid level {level_idx} must be [rows, cols]")
            rows, cols = level
            valid_range = range(1, 11)
            if rows not in valid_range or cols not in valid_range:
                raise ValueError(
                    f"Pyramid level {level_idx}: rows={rows}, cols={cols} - "
                    f"both must be in range [{valid_range.start}, {valid_range.stop - 1}]"
                )
            total_patches += rows * cols
        if total_patches > 1024:
            raise ValueError(f"Total patches ({total_patches}) exceeds maximum (1024)")
        return v

    @field_validator("input")
    @classmethod
    def validate_input(cls, v: Union[str, List[str]]) -> Union[str, List[str]]:
        if isinstance(v, str):
            if not v.strip():
                raise ValueError("Input cannot be empty")
        elif isinstance(v, list):
            if len(v) == 0:
                raise ValueError("Input list cannot be empty")
            if len(v) > MAX_BATCH_SIZE:
                raise ValueError(
                    f"Input list exceeds maximum batch size ({MAX_BATCH_SIZE})"
                )
            # Validate each item in the list is non-empty
            for idx, item in enumerate(v):
                if not isinstance(item, str):
                    raise ValueError(f"Input[{idx}] must be a string")
                if not item.strip():
                    raise ValueError(f"Input[{idx}] cannot be empty")
        return v


class Usage(BaseModel):
    """Token/resource usage statistics."""

    prompt_tokens: int = 0
    total_tokens: int = 0
    num_images: int = 0
    num_patches: int = 0


class Embedding(BaseModel):
    """Single embedding result."""

    object: str = "embedding"
    index: int
    embedding: Union[List[float], str]
    patch_metadata: Optional[Dict[str, Any]] = None


class EmbeddingsResponse(BaseModel):
    """Response model for embedding requests."""

    object: str = "list"
    data: List[Embedding]
    model: str
    usage: Usage = Field(default_factory=Usage)
    adaptor: Optional[str] = None
    model_revision: Optional[str] = None
    text_model_revision: Optional[str] = None
    embedding_dim: Optional[int] = None


class ErrorDetail(BaseModel):
    """Error detail for API error responses."""

    code: str
    message: str
    details: Optional[Dict[str, Any]] = None


class ErrorResponse(BaseModel):
    """API error response wrapper."""

    error: ErrorDetail


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    message: str


class ModelCard(BaseModel):
    """Model information."""

    id: str
    object: str = "model"
    created: int = 1704067200
    owned_by: str = "nvidia"


class ModelsResponse(BaseModel):
    """List models response."""

    object: str = "list"
    data: List[ModelCard]
