# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Image Preprocessing for C-RADIO v4.

Handles:
- Base64 image decoding via PIL
- Aspect-ratio preserving resize
- Always snap DOWN to multiple of 16 (no upsampling)
- Normalization to [0, 1]
- Pyramidal patch generation via torch.unfold (zero-copy)

Pipeline: Base64 → PIL → torch.Tensor → resize → patches
"""

import base64
import io
import logging
import math
import os
import re
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image

from .errors import (
    ErrorCode,
    ImageSizeMismatchError,
    ImageTooSmallError,
    PreprocessingError,
    PyramidConfigError,
    ValidationError,
)

logger = logging.getLogger("cradio.preprocessing")

# Constants - dimensions must be multiples of PATCH_SIZE
PATCH_SIZE = 16  # Model patch size (alignment requirement)
MIN_DIMENSION = PATCH_SIZE  # Minimum dimension = 1 patch
DEFAULT_MAX_PIXELS = 512 * 512  # Default v4 resolution
MAX_PIXELS_ENV = "CRADIO_MAX_PIXELS"


def get_max_pixels() -> int:
    """Get max pixels from environment or default."""
    env_value = os.environ.get(MAX_PIXELS_ENV)
    if env_value:
        try:
            return int(env_value)
        except ValueError:
            logger.warning(
                f"[CONFIG] Invalid {MAX_PIXELS_ENV}={env_value}, using default"
            )
    return DEFAULT_MAX_PIXELS


_use_PIL = os.environ.get("USE_PIL", None) is not None
decoder = None


def _get_decoder():
    """Load the native GPU codec only when a request actually needs it."""
    global decoder
    if decoder is None:
        from nvidia import nvimgcodec

        decoder = nvimgcodec.Decoder()
    return decoder


def _decode_single_bytes_to_tensor(
    image_bytes: bytes, device: str = "cuda"
) -> torch.Tensor:
    """Decode a single image bytes to tensor."""
    if _use_PIL or torch.device(device).type == "cpu":
        # Use PIL for decoding
        pil_img = Image.open(
            io.BytesIO(image_bytes), formats=["JPEG", "PNG", "WEBP"]
        ).convert("RGB")
        # Convert to torch tensor [H, W, C] -> [C, H, W], normalize to [0, 1]
        arr = np.array(pil_img)
        tensor = torch.from_numpy(arr).to(device)
        tensor = tensor.permute(2, 0, 1).float().div_(255.0)
    else:
        decoded = _get_decoder().decode(image_bytes)
        tensor = torch.as_tensor(decoded, device=device).float() / 255.0
        # HWC -> CHW
        tensor = tensor.permute(2, 0, 1)

    return tensor


def _decode_batch_bytes_to_tensor(
    image_bytes: List[bytes], device: str = "cuda"
) -> List[torch.Tensor]:
    """Decode a batch of image bytes to tensors."""

    results = []
    if _use_PIL or torch.device(device).type == "cpu":
        for img_bytes in image_bytes:
            pil_img = Image.open(
                io.BytesIO(img_bytes), formats=["JPEG", "PNG", "WEBP"]
            ).convert("RGB")
            arr = np.array(pil_img)
            tensor = torch.from_numpy(arr).to(device)
            # Convert to torch tensor [H, W, C] -> [C, H, W], normalize to [0, 1]
            tensor = tensor.permute(2, 0, 1).float().div_(255.0)
            results.append(tensor)
    else:
        decoded_images = _get_decoder().decode(image_bytes)
        for decoded_image in decoded_images:
            # Convert to torch tensor [H, W, C] -> [C, H, W], normalize to [0, 1]
            tensor = torch.as_tensor(decoded_image, device=device).float() / 255.0
            tensor = tensor.permute(2, 0, 1)
            results.append(tensor)

    return results


def decode_bytes_to_tensor(
    image_bytes: Union[bytes, List[bytes]],
    device: str = "cuda",
) -> Union[torch.Tensor, List[torch.Tensor]]:
    """Decode image bytes to tensor(s).

    Args:
        image_bytes: Single bytes object or list of bytes objects
        device: Target device for the tensor

    Returns:
        Single tensor if input is bytes, list of tensors if input is list
    """
    if isinstance(image_bytes, bytes):
        return _decode_single_bytes_to_tensor(image_bytes, device)

    return _decode_batch_bytes_to_tensor(image_bytes, device)


def decode_base64_uris(data_uris: List[str]) -> List[bytes]:
    """Decode base64 images to bytes.

    Args:
        data_uris: List of base64 data URIs

    Returns:
        List of bytes
    """
    results = []
    for data_uri in data_uris:
        # Extract base64 data
        if data_uri.startswith("data:"):
            match = re.match(r"data:image/([^;]+);base64,(.+)", data_uri)
            if not match:
                raise ValueError("Invalid data URI format")
            image_type = match.group(1)
            b64_data = match.group(2)
            logger.debug(f"[DECODE] Image type: {image_type}")
        else:
            b64_data = data_uri

        # Decode base64 to bytes
        image_bytes = base64.b64decode(b64_data)
        results.append(image_bytes)

    return results


def decode_base64_to_tensor(data_uri: str, device: str = "cuda") -> torch.Tensor:
    """Decode base64 image to tensor using PIL.

    Optimized: Transfer uint8 to GPU first, then normalize on GPU.

    Args:
        data_uri: Base64 encoded image data URI
        device: Target device for the tensor

    Returns:
        torch.Tensor: [C, H, W] float32 tensor in [0, 1] range

    Raises:
        ValueError: If data URI format is invalid
        RuntimeError: If decoding fails
    """

    image_bytes = decode_base64_uris([data_uri])[0]
    logger.debug(f"[DECODE] Decoded {len(image_bytes)} bytes from base64")

    tensor = decode_bytes_to_tensor(image_bytes, device=device)
    logger.info(f"[DECODE] Decoded: {tensor.shape} on {device}")

    return tensor


def ensure_minimum_model_input(
    images: torch.Tensor, minimum: int, max_inference_pixels: Optional[int] = None
) -> torch.Tensor:
    """Enforce the local profile's minimum for both whole images and patches.

    Existing preprocessing first honors max_pixels. If that yields a short edge
    below 384, this final model-input resize scales both axes together and aligns
    down to 16. The minimum takes precedence over the request's pixel budget,
    but the profile's independent final-area limit is checked before allocating
    an enlarged tensor. Existing base-v4 requests never call this function.
    """
    height, width = images.shape[-2:]
    if min(height, width) < MIN_DIMENSION:
        raise ImageTooSmallError(width, height, MIN_DIMENSION)
    target_h, target_w = height, width
    if min(height, width) < minimum:
        scale = minimum / min(height, width)
        target_h = max(minimum, int(height * scale) // PATCH_SIZE * PATCH_SIZE)
        target_w = max(minimum, int(width * scale) // PATCH_SIZE * PATCH_SIZE)
    if max_inference_pixels is not None and target_h * target_w > max_inference_pixels:
        raise ValidationError(
            f"Final model input ({target_w}x{target_h}) exceeds the per-image "
            f"inference limit of {max_inference_pixels} pixels",
            code=ErrorCode.IMAGE_TOO_LARGE,
            details={
                "input_width": width,
                "input_height": height,
                "final_width": target_w,
                "final_height": target_h,
                "max_inference_pixels": max_inference_pixels,
            },
        )
    if (target_h, target_w) == (height, width):
        return images
    return torch.nn.functional.interpolate(
        images, size=(target_h, target_w), mode="bilinear", align_corners=False
    )


def preprocess_tensor(
    tensor: torch.Tensor,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    target_size: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    """Preprocess tensor: resize (snap down to 16), already normalized to [0,1].

    Args:
        tensor: [C, H, W] tensor, values in [0, 1]
        max_pixels: Maximum allowed pixels
        target_size: Optional explicit (width, height) target

    Returns:
        torch.Tensor: [C, H, W] resized tensor
    """
    c, h, w = tensor.shape
    logger.debug(f"[PREPROCESS] Input: {c}x{h}x{w}")
    if min(w, h) < MIN_DIMENSION:
        raise ImageTooSmallError(w, h, MIN_DIMENSION)

    if target_size is not None:
        new_w, new_h = target_size
    else:
        new_w, new_h = compute_target_dimensions(w, h, max_pixels)
    if min(new_w, new_h) < MIN_DIMENSION:
        raise ImageTooSmallError(new_w, new_h, MIN_DIMENSION)

    if (new_w, new_h) != (w, h):
        logger.debug(
            f"[PREPROCESS] Resizing {w}x{h} -> {new_w}x{new_h} (mode=bilinear)"
        )
        tensor = torch.nn.functional.interpolate(
            tensor.unsqueeze(0),  # [1, C, H, W]
            size=(new_h, new_w),  # torch uses (height, width) order
            mode="bilinear",
            align_corners=False,
        ).squeeze(
            0
        )  # [C, H, W]

    logger.info(f"[PREPROCESS] Output: {tensor.shape}")
    return tensor


def preprocess_tensors_batch(
    tensors: List[torch.Tensor],
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> Tuple[List[torch.Tensor], List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Preprocess batch of tensors.

    Args:
        tensors: List of [C, H, W] tensors
        max_pixels: Maximum allowed pixels

    Returns:
        Tuple of (processed_tensors, original_sizes, processed_sizes)
    """
    logger.info(f"[BATCH] Preprocessing {len(tensors)} tensors")

    processed, original_sizes, processed_sizes = [], [], []

    for idx, t in enumerate(tensors):
        c, h, w = t.shape
        original_sizes.append((w, h))
        processed_t = preprocess_tensor(t, max_pixels=max_pixels)
        processed.append(processed_t)
        processed_sizes.append((processed_t.shape[-1], processed_t.shape[-2]))
        logger.debug(
            f"[BATCH] Tensor {idx}: {original_sizes[-1]} -> {processed_sizes[-1]}"
        )

    return processed, original_sizes, processed_sizes


def snap_down_to_multiple(value: int, multiple: int = PATCH_SIZE) -> int:
    """Snap value DOWN to multiple of 16 (floor division, no upsampling)."""
    result = (value // multiple) * multiple
    if result != value:
        logger.debug(f"[SNAP] {value} -> {result} (floor)")
    return result


def compute_target_dimensions(
    width: int, height: int, max_pixels: int = DEFAULT_MAX_PIXELS
) -> Tuple[int, int]:
    """Compute target dimensions respecting max pixel limit, snapped to 16."""
    logger.debug(f"[DIMS] Input: {width}x{height}, max_pixels={max_pixels}")
    if min(width, height) < MIN_DIMENSION:
        raise ImageTooSmallError(width, height, MIN_DIMENSION)

    current_pixels = width * height

    if current_pixels <= max_pixels:
        new_w = snap_down_to_multiple(width)
        new_h = snap_down_to_multiple(height)
    else:
        scale = math.sqrt(max_pixels / current_pixels)
        new_w = snap_down_to_multiple(int(width * scale))
        new_h = snap_down_to_multiple(int(height * scale))
        logger.debug(
            f"[DIMS] Scaled by {scale:.3f}: {width}x{height} -> {new_w}x{new_h}"
        )

    if new_w < MIN_DIMENSION or new_h < MIN_DIMENSION:
        logger.error(f"[DIMS] Result {new_w}x{new_h} below minimum")
        raise ImageTooSmallError(new_w, new_h, MIN_DIMENSION)

    logger.debug(f"[DIMS] Final: {new_w}x{new_h} ({new_w * new_h} pixels)")
    return new_w, new_h


def validate_pyramid(pyramid: List[List[int]]) -> int:
    """Validate pyramid configuration. Returns total patches."""
    if not pyramid or not isinstance(pyramid, list):
        raise PyramidConfigError("Pyramid must be a non-empty list", pyramid or [])

    total_patches = 0
    for level_idx, level in enumerate(pyramid):
        if not isinstance(level, (list, tuple)) or len(level) != 2:
            raise PyramidConfigError(f"Level {level_idx} must be [rows, cols]", pyramid)
        rows, cols = level
        valid_range = range(1, 11)
        if rows not in valid_range or cols not in valid_range:
            raise PyramidConfigError(
                f"Level {level_idx}: rows={rows}, cols={cols} - both must be in range [1, 10]",
                pyramid,
            )
        total_patches += rows * cols

    if total_patches > 1024:
        raise PyramidConfigError(
            f"Total patches ({total_patches}) exceeds 1024", pyramid
        )

    logger.debug(f"[PYRAMID] Validated: {len(pyramid)} levels, {total_patches} patches")
    return total_patches


def get_min_image_size_for_pyramid(pyramid: List[List[int]]) -> Tuple[int, int]:
    """Calculate minimum image dimensions required for a pyramid config.

    Each cell in every pyramid level must be at least 16 pixels to avoid upsampling.

    Args:
        pyramid: List of [rows, cols] pairs

    Returns:
        (min_width, min_height) required for the pyramid
    """
    if not pyramid:
        return (16, 16)

    max_rows = max(level[0] for level in pyramid)
    max_cols = max(level[1] for level in pyramid)

    # Each cell needs at least MIN_DIMENSION pixels
    return (max_cols * MIN_DIMENSION, max_rows * MIN_DIMENSION)


def validate_pyramid_for_image(
    pyramid: List[List[int]], width: int, height: int
) -> None:
    """Validate that pyramid config is compatible with image dimensions.

    Args:
        pyramid: List of [rows, cols] pairs
        width: Image width (after preprocessing)
        height: Image height (after preprocessing)

    Raises:
        PyramidConfigError: If any level would create cells < 16px
    """
    for level_idx, (rows, cols) in enumerate(pyramid):
        cell_w = width // cols
        cell_h = height // rows
        if cell_w < MIN_DIMENSION or cell_h < MIN_DIMENSION:
            min_w, min_h = get_min_image_size_for_pyramid([pyramid[level_idx]])
            raise PyramidConfigError(
                f"Level {level_idx} ({rows}x{cols}) needs image >= {min_w}x{min_h}, "
                f"got {width}x{height}. Reduce grid or use larger image.",
                pyramid,
            )


def create_pyramid_patches_batched(
    image: torch.Tensor,
    pyramid: List[List[int]],
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, List[dict]]]:
    """Generate pyramidal patches grouped by level for batched inference.

    1 resize per level, patches are memcopies:

    For each pyramid level:
    1. Compute patch target size (snap to 16, respect max_pixels)
    2. Resize the FULL GRID to (rows * target_h, cols * target_w) - Single resize
    3. Extract patches as memcopies (no per-patch interpolation)

    Returns:
        patches: Dict[level_idx, Tensor[num_patches, C, H, W]]
        metadata: Dict[level_idx, List[patch_metadata]]
    """
    c, h, w = image.shape
    device = image.device
    logger.info(
        f"[PYRAMID] Creating patches for {len(pyramid)} levels, image: {c}x{h}x{w}"
    )

    validate_pyramid(pyramid)
    validate_pyramid_for_image(pyramid, w, h)

    patches_by_level: Dict[int, torch.Tensor] = {}
    metadata_by_level: Dict[int, List[dict]] = {}

    for level_idx, (rows, cols) in enumerate(pyramid):
        num_patches = rows * cols

        if rows == 1 and cols == 1:
            # 1x1: Use the original image as-is (already snapped to 16)
            patches_by_level[level_idx] = image.unsqueeze(0)
            metadata_by_level[level_idx] = [
                {
                    "level": level_idx,
                    "grid": [rows, cols],
                    "row": 0,
                    "col": 0,
                    "patch_size": [w, h],
                    "source_region": [0, 0, w, h],
                }
            ]
            logger.debug(f"[PYRAMID] Level {level_idx}: 1x1 = {w}x{h}")
        else:
            # Step 1: Compute patch target size
            # Base patch size from original image
            base_patch_w = w // cols
            base_patch_h = h // rows

            # Apply the same floor alignment and minimum checks as whole images.
            target_patch_w, target_patch_h = compute_target_dimensions(
                base_patch_w, base_patch_h, max_pixels
            )

            # Step 2: Resize full grid (ONE resize operation)
            grid_w = cols * target_patch_w
            grid_h = rows * target_patch_h

            logger.debug(
                f"[PYRAMID] Level {level_idx}: {rows}x{cols} grid, "
                f"patch {target_patch_w}x{target_patch_h}, "
                f"grid {grid_w}x{grid_h}"
            )

            if grid_w != w or grid_h != h:
                resized = torch.nn.functional.interpolate(
                    image.unsqueeze(0),
                    size=(grid_h, grid_w),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
            else:
                resized = image

            # Step 3: Extract patches as memcopies (no interpolation)
            # Use unfold for efficient extraction
            # Reshape: [C, rows*patch_h, cols*patch_w] -> [C, rows, patch_h, cols, patch_w]
            # Then transpose and reshape to [rows*cols, C, patch_h, patch_w]
            patches = resized.unfold(1, target_patch_h, target_patch_h).unfold(
                2, target_patch_w, target_patch_w
            )
            # patches shape: [C, rows, cols, patch_h, patch_w]
            patches = patches.permute(1, 2, 0, 3, 4).contiguous()
            # patches shape: [rows, cols, C, patch_h, patch_w]
            patches = patches.view(num_patches, c, target_patch_h, target_patch_w)

            patches_by_level[level_idx] = patches

            # Build metadata
            level_metadata = []
            for row in range(rows):
                for col in range(cols):
                    level_metadata.append(
                        {
                            "level": level_idx,
                            "grid": [rows, cols],
                            "row": row,
                            "col": col,
                            "patch_size": [target_patch_w, target_patch_h],
                            "source_region": [
                                col * target_patch_w,
                                row * target_patch_h,
                                (col + 1) * target_patch_w,
                                (row + 1) * target_patch_h,
                            ],
                        }
                    )
            metadata_by_level[level_idx] = level_metadata

        logger.info(f"[PYRAMID] Level {level_idx}: {patches_by_level[level_idx].shape}")

    total = sum(t.shape[0] for t in patches_by_level.values())
    logger.info(f"[PYRAMID] Complete: {total} patches across {len(pyramid)} levels")
    return patches_by_level, metadata_by_level


def create_bulk_pyramid_batches(
    images: List[torch.Tensor],
    pyramid: List[List[int]],
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, List[dict]]]:
    """Create pyramid patches for multiple images, batched by level.

    For bulk_image: batch all 1x1s together, all 3x3s together, etc.
    All images MUST have same dimensions.
    """
    logger.info(f"[BULK_PYRAMID] Processing {len(images)} images")

    # Validate all images same size
    sizes = set((img.shape[-2], img.shape[-1]) for img in images)
    if len(sizes) > 1:
        logger.error(f"[BULK_PYRAMID] Size mismatch: {sizes}")
        raise ImageSizeMismatchError([list(s) for s in sizes])

    all_patches_by_level: Dict[int, List[torch.Tensor]] = {}
    all_metadata_by_level: Dict[int, List[dict]] = {}

    for img_idx, img_tensor in enumerate(images):
        patches_by_level, meta_by_level = create_pyramid_patches_batched(
            img_tensor, pyramid, max_pixels=max_pixels
        )

        for level_idx, batch in patches_by_level.items():
            if level_idx not in all_patches_by_level:
                all_patches_by_level[level_idx] = []
                all_metadata_by_level[level_idx] = []

            all_patches_by_level[level_idx].append(batch)
            for meta in meta_by_level[level_idx]:
                meta["image_index"] = img_idx
                all_metadata_by_level[level_idx].append(meta)

    final_patches: Dict[int, torch.Tensor] = {}
    for level_idx in sorted(all_patches_by_level.keys()):
        final_patches[level_idx] = torch.cat(all_patches_by_level[level_idx], dim=0)
        logger.info(
            f"[BULK_PYRAMID] Level {level_idx}: {final_patches[level_idx].shape}"
        )

    total = sum(t.shape[0] for t in final_patches.values())
    logger.info(f"[BULK_PYRAMID] Complete: {total} patches")
    return final_patches, all_metadata_by_level
