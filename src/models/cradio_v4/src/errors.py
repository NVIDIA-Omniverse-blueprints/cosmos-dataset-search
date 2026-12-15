# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Custom Error Types for C-RADIO v4.

Provides structured error handling with:
- Error classification codes
- HTTP status code mapping
- Detailed error context
"""

import logging
from enum import Enum
from typing import Any, Dict, Optional

logger = logging.getLogger("cradio.errors")


class ErrorCode(str, Enum):
    """Error classification codes for API responses."""

    # Validation errors (400 - Bad Request)
    INVALID_INPUT = "INVALID_INPUT"
    INVALID_IMAGE_FORMAT = "INVALID_IMAGE_FORMAT"
    INVALID_BASE64 = "INVALID_BASE64"
    IMAGE_DECODE_ERROR = "IMAGE_DECODE_ERROR"

    # Size/dimension errors (400 - Bad Request)
    IMAGE_SIZE_MISMATCH = "IMAGE_SIZE_MISMATCH"
    IMAGE_TOO_LARGE = "IMAGE_TOO_LARGE"
    IMAGE_TOO_SMALL = "IMAGE_TOO_SMALL"

    # Configuration errors (400 - Bad Request)
    PYRAMID_CONFIG_ERROR = "PYRAMID_CONFIG_ERROR"
    MAX_BATCH_EXCEEDED = "MAX_BATCH_EXCEEDED"
    UNSUPPORTED_REQUEST_TYPE = "UNSUPPORTED_REQUEST_TYPE"

    # Model errors (503 - Service Unavailable)
    MODEL_NOT_LOADED = "MODEL_NOT_LOADED"
    MODEL_LOAD_ERROR = "MODEL_LOAD_ERROR"

    # Processing errors (500 - Internal Server Error)
    PREPROCESSING_ERROR = "PREPROCESSING_ERROR"
    INFERENCE_ERROR = "INFERENCE_ERROR"
    GPU_MEMORY_ERROR = "GPU_MEMORY_ERROR"

    # System errors (500 - Internal Server Error)
    INTERNAL_ERROR = "INTERNAL_ERROR"


class CRadioError(Exception):
    """Base exception for C-RADIO v4."""

    def __init__(
        self,
        message: str,
        code: ErrorCode,
        details: Optional[Dict[str, Any]] = None,
        status_code: int = 500,
    ):
        super().__init__(message)
        self.message = message
        self.code = code
        self.details = details or {}
        self.status_code = status_code

        logger.error(
            f"[{code.value}] {message}",
            extra={"code": code.value, "details": self.details},
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to API response format."""
        return {
            "error": {
                "code": self.code.value,
                "message": self.message,
                "details": self.details,
            }
        }


class ValidationError(CRadioError):
    """Input validation errors - 400 Bad Request."""

    def __init__(
        self,
        message: str,
        code: ErrorCode = ErrorCode.INVALID_INPUT,
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(message, code, details, status_code=400)


class ImageSizeMismatchError(ValidationError):
    """Raised when bulk_image has images of different sizes."""

    def __init__(self, sizes: list):
        super().__init__(
            message="All images in bulk_image request must have the same dimensions for batched processing.",
            code=ErrorCode.IMAGE_SIZE_MISMATCH,
            details={"found_sizes": sizes},
        )


class ImageTooSmallError(ValidationError):
    """Image is below minimum dimensions."""

    def __init__(self, width: int, height: int, min_size: int = 16):
        super().__init__(
            message=f"Image size ({width}x{height}) is below minimum ({min_size}x{min_size})",
            code=ErrorCode.IMAGE_TOO_SMALL,
            details={"width": width, "height": height, "min_size": min_size},
        )


class ImageDecodeError(ValidationError):
    """Failed to decode image from base64 or bytes."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            message=f"Failed to decode image: {message}",
            code=ErrorCode.IMAGE_DECODE_ERROR,
            details=details,
        )


class PyramidConfigError(ValidationError):
    """Invalid pyramid configuration."""

    def __init__(self, message: str, pyramid: list):
        super().__init__(
            message=message,
            code=ErrorCode.PYRAMID_CONFIG_ERROR,
            details={"pyramid": pyramid},
        )


class MaxBatchExceededError(ValidationError):
    """Batch size exceeds maximum allowed."""

    def __init__(self, actual: int, maximum: int):
        super().__init__(
            message=f"Batch size ({actual}) exceeds maximum allowed ({maximum})",
            code=ErrorCode.MAX_BATCH_EXCEEDED,
            details={"actual": actual, "maximum": maximum},
        )


class ModelError(CRadioError):
    """Model-related errors - 503 Service Unavailable."""

    def __init__(
        self,
        message: str,
        code: ErrorCode = ErrorCode.MODEL_NOT_LOADED,
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(message, code, details, status_code=503)


class ModelNotLoadedError(ModelError):
    """Model is not loaded and ready for inference."""

    def __init__(self):
        super().__init__(
            message="Model is not loaded. Service is starting up.",
            code=ErrorCode.MODEL_NOT_LOADED,
        )


class ProcessingError(CRadioError):
    """Processing errors - 500 Internal Server Error."""

    def __init__(
        self,
        message: str,
        code: ErrorCode = ErrorCode.INTERNAL_ERROR,
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(message, code, details, status_code=500)


class PreprocessingError(ProcessingError):
    """Error during image preprocessing."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            message=f"Preprocessing error: {message}",
            code=ErrorCode.PREPROCESSING_ERROR,
            details=details,
        )


class InferenceError(ProcessingError):
    """Error during model inference."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            message=f"Inference error: {message}",
            code=ErrorCode.INFERENCE_ERROR,
            details=details,
        )


class GPUMemoryError(ProcessingError):
    """GPU out of memory error."""

    def __init__(self, message: str = "GPU out of memory"):
        super().__init__(
            message=message,
            code=ErrorCode.GPU_MEMORY_ERROR,
            details={"suggestion": "Reduce batch size or image dimensions"},
        )
