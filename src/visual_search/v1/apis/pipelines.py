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

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from src.visual_search.common.models import PipelineMode, PipelinesResponse
from src.visual_search.common.pipelines import draw_pipeline as draw_haystack_pipeline
from src.visual_search.common.pipelines import get_all_pipelines

router = APIRouter()


@router.get(
    "/pipelines",
    response_model=PipelinesResponse,
    responses={
        200: {"description": "Successful pipeline listing."},
    },
    tags=["Pipelines"],
    summary="List pipelines",
    description="""
        Returns a list of pipelines supported by the service.
        Take note of the `enabled` and `missing` attributes in
        the response. `enabled` will indicate whether or not a
        pipeline is usable. If `enabled` is `false`, that means
        that the service was not configured with the correct
        set of ENV vars. The `missing` array will list off the
        ENV vars that need to be passed into the service to
        enable the pipeline.
    """,
    operation_id="get_pipelines",
)
def get_pipelines() -> PipelinesResponse:
    """Retrieve all collections."""
    pipelines = get_all_pipelines()
    return PipelinesResponse(pipelines=list(pipelines.values()))


@router.get(
    "/pipelines/draw/{name}",
    responses={
        200: {"description": "Draw pipeline, either in index or query mode."},
        404: {"description": "Pipeline does not exist or is disabled."},
    },
    tags=["Pipelines"],
    summary="Draw pipeline",
    description="""Draws pipeline processing graph in index or query mode.""",
    operation_id="draw_pipeline",
)
def draw_pipeline(name: str, mode: PipelineMode = PipelineMode.INDEX) -> Response:
    """Draw pipeline."""
    try:
        image_bytes = draw_haystack_pipeline(name, mode.value)
    except KeyError:
        raise HTTPException(
            status_code=404,
            detail=(f"Requested pipeline {name} does not exist or is disabled!"),
        )
    return Response(image_bytes, media_type="image/png")


@router.get(
    "/ready", tags=["Health"], summary="Check selected vector storage readiness"
)
def get_ready() -> dict:
    from src.haystack.components.vector_store import backend_for_store, selected_backend
    from src.visual_search.common.pipelines import (
        enabled_pipelines,
        get_document_stores,
    )

    backend = selected_backend()
    stores = {
        store
        for pipeline in enabled_pipelines.values()
        for store in get_document_stores(pipeline.index_pipeline)
    }
    if not stores:
        raise HTTPException(503, "No storage-backed pipeline is ready")
    try:
        for store in stores:
            if backend_for_store(store) != backend:
                raise RuntimeError("Pipeline storage does not match selected backend")
            store.client.list_collections()
    except Exception as exc:
        raise HTTPException(503, "Selected vector storage is not ready") from exc
    return {"status": "ready", "backend": backend}
