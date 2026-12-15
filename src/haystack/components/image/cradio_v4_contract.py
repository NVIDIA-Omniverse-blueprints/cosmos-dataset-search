# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable embedding-space identity for the C-RADIO v4 pipelines."""

import hashlib
import json
import os
import re
from pathlib import Path

MODEL = "nvidia/c-radio-v4-h"
MODEL_REVISION = "0057b339059c0b9e1b4ba996f975410ebbfdfcc8"
TEXT_MODEL_REVISION = "a713301b217d38485fb2204c808367d10bc3cc40"
ADAPTOR = "siglip2-g"
EMBEDDING_DIM = 1536
MAX_PIXELS = 512 * 512
PIPELINES = frozenset(
    {
        "cradio_simple_v4_image_search_milvus",
        "cradio_pyramid_v4_image_search_milvus",
    }
)
RETIRED_V3_PIPELINES = frozenset(
    {"cradio_simple_image_search_milvus", "cradio_pyramid_image_search_milvus"}
)
PROVENANCE_KEY = "embedding_provenance"
AV_MODEL = "nvidia/c-radio-v4-h-av"
AV_MODEL_REVISION = "2d825817ef75b12d7f20e44fa21b555cca94d63c"
FINETUNED_MODEL = "nvidia/c-radio-v4-h-cds-av-ft-local"
FINETUNED_PROFILE = "c-radio_v4-h-cds-av-ft-local"
FINETUNED_DIM = 512
FINETUNED_RECIPE = "cds-av-ft-pca512-min384-v1"
FINETUNED_PIPELINES = frozenset(
    {
        "cradio_simple_v4_finetuned_image_search_milvus",
        "cradio_pyramid_v4_finetuned_image_search_milvus",
    }
)
ALL_PIPELINES = PIPELINES | FINETUNED_PIPELINES


def embedding_provenance(pipeline_id=None):
    """Return a new identity dictionary, safe to persist with a collection."""
    if pipeline_id in FINETUNED_PIPELINES:
        return finetuned_embedding_provenance()
    return {
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "text_model_revision": TEXT_MODEL_REVISION,
        "adaptor": ADAPTOR,
        "embedding_dim": EMBEDDING_DIM,
    }


def finetuned_embedding_provenance(manifest_path=None):
    """Use the published AV identity unless a local bundle is explicitly selected.

    For a local override, the model service verifies checkpoint and PCA bytes.
    Both sides derive its identity from those hashes and the serving recipe.
    """
    manifest_path = manifest_path or os.environ.get("CRADIO_V4_FINETUNED_MANIFEST")
    if not manifest_path:
        return {
            "model": AV_MODEL,
            "model_revision": AV_MODEL_REVISION,
            "text_model_revision": TEXT_MODEL_REVISION,
            "adaptor": ADAPTOR,
            "embedding_dim": FINETUNED_DIM,
        }
    try:
        manifest = json.loads(Path(manifest_path).read_text())
    except (OSError, ValueError) as exc:
        raise ValueError("Cannot read C-RADIO v4 finetuned local-model.json") from exc
    if (
        not isinstance(manifest, dict)
        or type(manifest.get("schema_version")) is not int
        or manifest["schema_version"] != 1
        or manifest.get("profile") != FINETUNED_PROFILE
        or manifest.get("recipe") != FINETUNED_RECIPE
    ):
        raise ValueError("Incompatible C-RADIO v4 finetuned manifest profile or recipe")
    if manifest.get("pca") is None:
        raise ValueError(
            "C-RADIO v4 finetuned 512D inference requires matching eigenvectors.npy; "
            "the local checkpoint bundle is incomplete"
        )
    hashes = {}
    for name, filename in (
        ("checkpoint", "c-radio_v4-h_half-cds-av-ft.pth.tar"),
        ("pca", "eigenvectors.npy"),
    ):
        artifact = manifest.get(name)
        if (
            not isinstance(artifact, dict)
            or artifact.get("path") != filename
            or type(artifact.get("size")) is not int
            or artifact["size"] <= 0
            or not isinstance(artifact.get("sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", artifact["sha256"])
        ):
            raise ValueError(f"Invalid C-RADIO v4 finetuned {name} manifest entry")
        hashes[f"{name}_sha256"] = artifact["sha256"]
    identity = {**hashes, "recipe": FINETUNED_RECIPE}
    revision = (
        "local-sha256:"
        + hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
    )
    if manifest.get("model_revision") != revision:
        raise ValueError(
            "C-RADIO v4 finetuned manifest revision does not match its assets"
        )
    return {
        "model": FINETUNED_MODEL,
        "model_revision": revision,
        "text_model_revision": TEXT_MODEL_REVISION,
        "adaptor": ADAPTOR,
        "embedding_dim": FINETUNED_DIM,
    }
