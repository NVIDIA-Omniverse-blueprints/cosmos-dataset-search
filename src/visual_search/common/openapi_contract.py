# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Response documentation models; these do not validate or transform responses."""

from datetime import datetime
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel

from .models import ErrorResponse, LinearClassifierBase
from .refinement_contract import RefinementError


class HTTPErrorResponse(BaseModel):
    detail: Union[str, Dict[str, Any]]


class RequestValidationIssue(BaseModel):
    type: str
    loc: List[Union[str, int]]
    msg: str
    ctx: Optional[Dict[str, Any]] = None


class RequestValidationResponse(BaseModel):
    detail: List[RequestValidationIssue]


class RefinementErrorResponse(BaseModel):
    detail: RefinementError


def error_responses(*codes):
    """Describe existing handlers without installing a new response serializer."""
    descriptions = {
        400: "The request or service configuration is invalid.",
        403: "Access denied: the supplied credentials do not allow this operation.",
        404: "The requested resource does not exist.",
        409: "The request conflicts with the collection or job state.",
        410: "The referenced resource has expired.",
        413: "The uploaded file exceeds the byte limit.",
        415: "The media type is not supported by the indexing pipeline.",
        422: "Invalid request. Detail can be a validation list or an HTTP error; legacy input errors use the error envelope.",
        429: "The queue has reached its configured capacity.",
        500: "An internal operation failed.",
        502: "An upstream media or storage service failed.",
        503: "A required service is unavailable or not configured.",
    }
    result = {}
    for code in codes:
        model = HTTPErrorResponse
        if code == 422:
            model = Union[HTTPErrorResponse, RequestValidationResponse, ErrorResponse]
        elif code == 500:
            model = Union[HTTPErrorResponse, ErrorResponse]
        result[code] = {"description": descriptions[code], "model": model}
    return result


class ClassifierExportResponse(LinearClassifierBase):
    label: str
    collection_id: str
    trained_at: datetime


class CaptionWriteResponse(BaseModel):
    status: str
    clip_id: str


class CaptionUploadResponse(BaseModel):
    status: str
    rows_inserted: int


class CaptionRewriteStatus(BaseModel):
    enabled: bool


class CaptionStatsResponse(BaseModel):
    total_captions: int
    unique_clips: int


class CaptionEntry(BaseModel):
    caption: str
    start_time: Optional[float]
    end_time: Optional[float]
