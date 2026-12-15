# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Collection-level guards for the fixed v4 embedding space."""

from fastapi import HTTPException

from src.haystack.components.image.cradio_v4_contract import (
    ALL_PIPELINES,
    PROVENANCE_KEY,
    RETIRED_V3_PIPELINES,
    embedding_provenance,
)


def collection_init_params(pipeline_id, init_params):
    if pipeline_id not in ALL_PIPELINES:
        return init_params
    params = dict(init_params or {})
    expected = {**embedding_provenance(pipeline_id), "pipeline": pipeline_id}
    if PROVENANCE_KEY in params and params[PROVENANCE_KEY] != expected:
        raise HTTPException(422, "C-RADIO v4 collection provenance is incompatible")
    params[PROVENANCE_KEY] = expected
    return params


def collection_metadata_config(pipeline_id, metadata_config):
    if pipeline_id not in ALL_PIPELINES:
        return metadata_config
    if not metadata_config.allow_dynamic_schema:
        raise HTTPException(
            422, "C-RADIO v4 requires dynamic metadata for embedding provenance"
        )
    if pipeline_id not in {
        "cradio_pyramid_v4_image_search_milvus",
        "cradio_pyramid_v4_finetuned_image_search_milvus",
    }:
        return metadata_config
    from src.haystack.components.milvus.schema_utils import MetadataField

    fields = list(metadata_config.fields)
    image_id = next((field for field in fields if field.name == "image_id"), None)
    if image_id is None:
        fields.append(MetadataField(name="image_id", dtype="VARCHAR", max_length=64))
    elif image_id.dtype != "VARCHAR" or image_id.max_length < 36:
        raise HTTPException(
            422, "C-RADIO v4 pyramid image_id must be VARCHAR with max_length >= 36"
        )
    return metadata_config.model_copy(update={"fields": fields})


def validate_collection_provenance(collection):
    if collection.pipeline in RETIRED_V3_PIPELINES:
        raise HTTPException(
            409,
            "This collection uses C-RADIO v3. Re-ingest the source media in a new v4 collection.",
        )
    if collection.pipeline not in ALL_PIPELINES:
        return
    expected = {
        **embedding_provenance(collection.pipeline),
        "pipeline": collection.pipeline,
    }
    if (collection.init_params or {}).get(PROVENANCE_KEY) != expected:
        raise HTTPException(
            409,
            "C-RADIO v4 collection provenance is missing or incompatible; create a new v4 collection",
        )


def reject_external_vectors(pipeline_id):
    if pipeline_id in ALL_PIPELINES:
        raise HTTPException(
            422,
            "C-RADIO v4 requires image media; external vectors have no verified provenance",
        )


def validate_search_query(pipeline_id, query):
    if pipeline_id not in ALL_PIPELINES:
        return
    from src.visual_search.common.models import ImageQuery, TextQuery

    queries = query if isinstance(query, (list, tuple)) else [query]
    if not queries or any(
        not isinstance(item, (TextQuery, ImageQuery)) for item in queries
    ):
        raise HTTPException(
            422,
            "C-RADIO v4 accepts text and image queries; external vectors have no verified provenance",
        )
