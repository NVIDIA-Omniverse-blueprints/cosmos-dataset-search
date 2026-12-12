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

from datetime import datetime
from typing import Optional
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException, Query

from src.visual_search.common import db_models
from src.visual_search.common.models import (
    Dataset,
    DatasetCreate,
    DatasetListResponse,
    DatasetPatch,
    DatasetResponse,
    DeleteResponse,
    make_path_with_id_restrictions,
)

router = APIRouter()


@router.post(
    "/datasets",
    response_model=DatasetResponse,
    responses={
        200: {"description": "Dataset successfully created."},
        409: {"description": "Dataset ID specified already exists."},
        422: {"description": "Unable to create dataset, invalid parameters provided."},
    },
    tags=["Datasets"],
    summary="Create a dataset",
    operation_id="create_dataset",
)
def create_dataset(
    *,
    dataset: DatasetCreate,
    id: Optional[UUID] = Query(None, description="Optional custom ID for the new dataset"),
) -> DatasetResponse:
    """Create a new dataset that defines storage configuration for a set of documents."""
    stored_dataset = Dataset(
        name=dataset.name,
        storage_secrets=dataset.storage_secrets,
        storage_template=dataset.storage_template,
        id=str(id) if id is not None else str(uuid4()),
        created_at=datetime.utcnow(),
    )
    db_models.create_dataset(stored_dataset)
    return DatasetResponse(dataset=stored_dataset)


@router.get(
    "/datasets",
    response_model=DatasetListResponse,
    responses={
        200: {"description": "Successful dataset listing."},
    },
    tags=["Datasets"],
    summary="List all datasets",
    operation_id="get_datasets",
)
def get_datasets() -> DatasetListResponse:
    """Retrieve all datasets."""
    datasets = db_models.list_datasets()
    return DatasetListResponse(datasets=datasets)


@router.get(
    "/datasets/{dataset_id}",
    response_model=DatasetResponse,
    responses={
        200: {"description": "Successful dataset retrieval."},
        404: {"description": "Dataset does not exist."},
    },
    tags=["Datasets"],
    summary="Return dataset details",
    operation_id="get_dataset",
)
def get_dataset(
    dataset_id: str = make_path_with_id_restrictions("Identifier for the dataset."),
) -> DatasetResponse:
    """Retrieve a dataset by ID."""
    dataset = db_models.get_dataset(dataset_id)
    return DatasetResponse(dataset=dataset)


@router.patch(
    "/datasets/{dataset_id}",
    response_model=DatasetResponse,
    responses={
        200: {"description": "Successful update of dataset."},
        404: {"description": "Dataset does not exist."},
        422: {"description": "Unable to update dataset due to validation error."},
    },
    tags=["Datasets"],
    summary="Update a dataset",
    operation_id="update_dataset",
)
def update_dataset(
    *,
    dataset_id: str = make_path_with_id_restrictions("Identifier for the dataset."),
    patch: DatasetPatch,
) -> DatasetResponse:
    """Update a dataset's mutable attributes."""
    updates = {}
    if patch.name is not None:
        updates["name"] = patch.name
    if patch.storage_secrets is not None:
        updates["storage_secrets"] = patch.storage_secrets
    if patch.storage_template is not None:
        updates["storage_template"] = patch.storage_template

    updated_dataset = db_models.update_dataset(dataset_id, updates)
    return DatasetResponse(dataset=updated_dataset)


@router.delete(
    "/datasets/{dataset_id}",
    response_model=DeleteResponse,
    responses={
        200: {"description": "Successful dataset deletion."},
        404: {"description": "Dataset does not exist."},
    },
    tags=["Datasets"],
    summary="Delete a dataset",
    operation_id="delete_dataset",
)
def delete_dataset(
    dataset_id: str = make_path_with_id_restrictions("Identifier for the dataset."),
) -> DeleteResponse:
    """Delete a dataset by ID. Does not affect documents already indexed with this dataset_id."""
    db_models.delete_dataset(dataset_id)
    return DeleteResponse(
        message=f"Dataset {dataset_id} deleted successfully.",
        id=dataset_id,
        deleted_at=datetime.utcnow(),
    )
