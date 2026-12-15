# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Image processing Haystack components."""

# Image patching components
from src.haystack.components.image.image_patching import (
    BoundingBoxPatchSplitting,
    MultiScalePatchSplitting,
)

# CLIP components - optional, requires Triton client
# Guard import since Triton may not be available in all environments
try:
    from src.haystack.components.image.clip_embedder import (
        ClipDocumentEmbedder,
        ClipTextEmbedder,
    )
    _CLIP_AVAILABLE = True
except ImportError:
    ClipDocumentEmbedder = None  # type: ignore
    ClipTextEmbedder = None  # type: ignore
    _CLIP_AVAILABLE = False

__all__ = [
    # Image patching components
    "BoundingBoxPatchSplitting",
    "MultiScalePatchSplitting",
    # CLIP components (optional)
    "ClipDocumentEmbedder",
    "ClipTextEmbedder",
]
