# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared collection recipe and lifecycle contracts for temporal video windows."""

from typing import Any, Dict, List

from fastapi import HTTPException

from src.haystack.components.milvus.schema_utils import DataType, MetadataField

PYRAMIDAL_PIPELINE = "cosmos_pyramidal_video_search_milvus"
PREEMBEDDED_ERROR = (
    "Pyramidal collections require source videos or video_frames through the "
    "documents endpoint; precomputed embeddings and bulk Parquet imports are not "
    "supported because they bypass temporal expansion and source replacement."
)


def temporal_pyramid_for_collection(collection) -> List[int]:
    """Read the persisted recipe, accepting legacy comma-separated tags."""
    params = collection.init_params or {}
    tags = collection.tags or {}
    levels = params.get("temporal_pyramid", tags.get("temporal_pyramid", [1, 2, 4]))
    if isinstance(levels, str):
        try:
            levels = [int(value.strip()) for value in levels.split(",")]
        except ValueError:
            levels = None
    if (
        not isinstance(levels, list)
        or not levels
        or any(type(level) is not int or level < 1 for level in levels)
    ):
        raise HTTPException(
            422, "temporal_pyramid must be a nonempty list of positive integers"
        )
    return list(levels)


def prepare_pyramidal_collection(collection):
    """Persist the recipe and make grouping possible on default collection creation."""
    if collection.pipeline != PYRAMIDAL_PIPELINE:
        return collection
    collection = collection.model_copy(deep=True)
    levels = temporal_pyramid_for_collection(collection)
    collection.init_params = {
        **(collection.init_params or {}),
        "temporal_pyramid": levels,
    }
    collection.tags = {
        **(collection.tags or {}),
        "temporal_pyramid": ",".join(map(str, levels)),
        "temporal_windows_per_clip": sum(levels),
    }
    if not collection.metadata_config.allow_dynamic_schema:
        raise HTTPException(
            422,
            "Pyramidal collections require dynamic metadata for optional source URLs and window metadata",
        )
    fields = collection.metadata_config.fields
    parents = [field for field in fields if field.name == "parent_clip_id"]
    if len(parents) > 1 or (
        parents
        and (parents[0].dtype != DataType.VARCHAR or parents[0].max_length < 255)
    ):
        raise HTTPException(
            422,
            "parent_clip_id must be a single static VARCHAR field with max_length >= 255",
        )
    if not parents:
        fields.append(
            MetadataField(name="parent_clip_id", dtype=DataType.VARCHAR, max_length=255)
        )
    # Legacy client configs made source_url required, although frame/base64 inputs
    # have no URL. Preserve it as optional dynamic metadata instead.
    collection.metadata_config.fields = [
        field for field in fields if field.name != "source_url"
    ]
    return collection


def source_windows_filter(source_ids: List[str]) -> Dict[str, Any]:
    """Select every window for exactly the supplied upload identities."""
    # Match the caption identity resolver: dynamic JSON IN can miss sealed rows
    # on Milvus versions used by existing deployments.
    return {
        "operator": "OR",
        "conditions": [
            {"field": "meta.source_id", "operator": "==", "value": source_id}
            for source_id in source_ids
        ],
    }
