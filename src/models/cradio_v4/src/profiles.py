# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The independent C-RADIOv4-H serving contract."""

import os
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from .local_assets import LOCAL_MODEL_ID, LOCAL_PROFILE_VERSION, load_local_manifest


@dataclass(frozen=True)
class ModelProfile:
    version: str = "c-radio_v4-h"
    model_id: str = "nvidia/c-radio-v4-h"
    default_adaptor: str = "siglip2-g"
    adaptors: tuple[str, ...] = ("siglip2-g",)
    embedding_dim: int = 1536
    max_pixels: int = 512 * 512
    normalized: bool = True
    min_input_dimension: int = 0
    max_inference_pixels: int | None = None
    local_assets: bool = False
    model_revision: str = "0057b339059c0b9e1b4ba996f975410ebbfdfcc8"
    radio_revision: str = "4ffaf15d0ff48197c194e306772bdb5fb92db230"
    text_model_revision: str = "a713301b217d38485fb2204c808367d10bc3cc40"


PROFILE = ModelProfile()
AV_PROFILE = replace(
    PROFILE,
    version="c-radio_v4-h-av",
    model_id="nvidia/c-radio-v4-h-av",
    embedding_dim=512,
    min_input_dimension=384,
    max_inference_pixels=1024 * 1024,
    model_revision="2d825817ef75b12d7f20e44fa21b555cca94d63c",
)
AV_CHECKPOINT = "models/c-radio_v4-h_half_av.pth.tar"
AV_PCA = "models/c-radio_v4-h_half_av-eigenvectors.npy"


@lru_cache(maxsize=4)
def _local_profile(directory: str) -> ModelProfile:
    """Verify immutable mounted assets once when selecting the local profile."""
    receipt = load_local_manifest(directory)
    return replace(
        PROFILE,
        version=LOCAL_PROFILE_VERSION,
        model_id=LOCAL_MODEL_ID,
        embedding_dim=512,
        min_input_dimension=384,
        # Service admission ceiling after the minimum resize, independent of the
        # request budget. Ordinary 384x768 inputs remain valid; extreme aspect
        # ratios cannot expand into unbounded allocations. This is not a batch
        # memory guarantee or the upstream model's maximum resolution.
        max_inference_pixels=1024 * 1024,
        local_assets=True,
        model_revision=receipt["model_revision"],
    )


def get_profile(version: str | None = None) -> ModelProfile:
    version = version or os.environ.get("MODEL_VERSION", PROFILE.version)
    if version == AV_PROFILE.version:
        return AV_PROFILE
    if version == LOCAL_PROFILE_VERSION:
        directory = os.environ.get("CRADIO_V4_LOCAL_ASSETS")
        if not directory:
            raise ValueError("Local fine-tuned profile requires CRADIO_V4_LOCAL_ASSETS")
        return _local_profile(str(Path(directory).resolve()))
    if version != PROFILE.version:
        raise ValueError(f"Unsupported MODEL_VERSION: {version}")
    return PROFILE
