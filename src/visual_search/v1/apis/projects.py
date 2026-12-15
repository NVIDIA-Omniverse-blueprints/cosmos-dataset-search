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

import csv
import io
from datetime import datetime
from typing import Optional
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

from src.visual_search.common import db_models
from src.visual_search.common.downloads import attachment_content_disposition
from src.visual_search.common.models import (
    DeleteResponse,
    Project,
    ProjectCreate,
    ProjectListResponse,
    ProjectPatch,
    ProjectResponse,
    ProjectUnavailableResponse,
    SaveDocumentsRequest,
    SaveDocumentsResponse,
    make_path_with_id_restrictions,
)

router = APIRouter()


@router.post(
    "/projects",
    response_model=ProjectResponse,
    responses={
        200: {"description": "Project successfully created."},
        409: {"description": "Project ID specified already exists."},
        422: {"description": "Unable to create project, invalid parameters provided."},
    },
    tags=["Projects"],
    summary="Create a project",
    operation_id="create_project",
)
def create_project(
    *,
    project: ProjectCreate,
    id: Optional[UUID] = Query(
        None, description="Optional custom ID for the new project"
    ),
) -> ProjectResponse:
    """Create a new project that groups collections."""
    stored_project = Project(
        name=project.name,
        description=project.description,
        collection_ids=project.collection_ids,
        saved_documents=project.saved_documents,
        id=str(id) if id is not None else str(uuid4()),
        created_at=datetime.utcnow(),
    )
    db_models.create_project(stored_project)
    return ProjectResponse(project=stored_project)


@router.get(
    "/projects",
    response_model=ProjectListResponse,
    responses={
        200: {"description": "Successful project listing."},
    },
    tags=["Projects"],
    summary="List all projects",
    operation_id="get_projects",
)
def get_projects() -> ProjectListResponse:
    """Return readable projects and identify individual unavailable payloads."""
    errors = []
    projects = db_models.list_projects(errors=errors)
    return ProjectListResponse(projects=projects, errors=errors)


@router.get(
    "/projects/{project_id}",
    response_model=ProjectResponse,
    responses={
        200: {"description": "Successful project retrieval."},
        404: {"description": "Project does not exist."},
        503: {
            "description": "The project's stored payload is unavailable.",
            "model": ProjectUnavailableResponse,
        },
    },
    tags=["Projects"],
    summary="Return project details",
    operation_id="get_project",
)
def get_project(
    project_id: str = make_path_with_id_restrictions("Identifier for the project."),
) -> ProjectResponse:
    """Retrieve a project by ID."""
    project = db_models.get_project(project_id)
    return ProjectResponse(project=project)


@router.patch(
    "/projects/{project_id}",
    response_model=ProjectResponse,
    responses={
        200: {"description": "Successful update of project."},
        404: {"description": "Project does not exist."},
        422: {"description": "Unable to update project due to validation error."},
    },
    tags=["Projects"],
    summary="Update a project",
    description="Update a project's name, description, collection_ids, or saved_documents. "
    "Collection IDs are stored without existence checks and remain after collection deletion.",
    operation_id="update_project",
)
def update_project(
    *,
    project_id: str = make_path_with_id_restrictions("Identifier for the project."),
    patch: ProjectPatch,
) -> ProjectResponse:
    """Update a project's mutable attributes."""
    updates = {}
    if patch.name is not None:
        updates["name"] = patch.name
    if patch.description is not None:
        updates["description"] = patch.description
    if patch.collection_ids is not None:
        updates["collection_ids"] = patch.collection_ids
    if patch.saved_documents is not None:
        updates["saved_documents"] = patch.saved_documents

    updated_project = db_models.update_project(project_id, updates)
    return ProjectResponse(project=updated_project)


@router.post(
    "/projects/{project_id}/documents",
    response_model=SaveDocumentsResponse,
    responses={
        200: {"description": "Documents successfully saved to the project."},
        404: {"description": "Project does not exist."},
        422: {"description": "Invalid parameters provided."},
    },
    tags=["Projects"],
    summary="Save search results to a project",
    operation_id="save_documents_to_project",
)
def save_documents_to_project(
    *,
    project_id: str = make_path_with_id_restrictions("Identifier for the project."),
    request: SaveDocumentsRequest,
) -> SaveDocumentsResponse:
    """Append search result documents to a project's saved document list."""
    project = db_models.get_project(project_id)
    updated_docs = (project.saved_documents or []) + request.documents
    updated_project = db_models.update_project(
        project_id, {"saved_documents": updated_docs}
    )
    return SaveDocumentsResponse(
        project=updated_project, saved_count=len(request.documents)
    )


@router.delete(
    "/projects/{project_id}",
    response_model=DeleteResponse,
    responses={
        200: {"description": "Successful project deletion."},
        404: {"description": "Project does not exist."},
    },
    tags=["Projects"],
    summary="Delete a project",
    operation_id="delete_project",
)
def delete_project(
    project_id: str = make_path_with_id_restrictions("Identifier for the project."),
) -> DeleteResponse:
    """Delete a project by ID. Does not delete the underlying collections."""
    db_models.delete_project(project_id)
    return DeleteResponse(
        message=f"Project {project_id} deleted successfully.",
        id=project_id,
        deleted_at=datetime.utcnow(),
    )


@router.get(
    "/projects/{project_id}/export",
    responses={
        200: {
            "description": "CSV file of saved documents.",
            "content": {"text/csv": {}},
        },
        404: {"description": "Project does not exist or has no saved documents."},
    },
    tags=["Projects"],
    summary="Download saved documents as CSV",
    operation_id="export_project_csv",
)
def export_project_csv(
    project_id: str = make_path_with_id_restrictions("Identifier for the project."),
) -> StreamingResponse:
    """Download the project's saved search results as a CSV file."""
    project = db_models.get_project(project_id)
    docs = project.saved_documents or []
    if not docs:
        raise HTTPException(status_code=404, detail="No saved documents in project.")

    # Collect all keys across all documents, excluding raw embeddings
    keys = list(
        dict.fromkeys(k for doc in docs for k in doc.keys() if k != "embedding")
    )

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=keys, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(docs)

    filename = f"project_{project.name.replace(' ', '_')}_results.csv"
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": attachment_content_disposition(filename)},
    )
