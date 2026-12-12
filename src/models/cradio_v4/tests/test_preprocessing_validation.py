# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Image decoding and geometry reject invalid work before allocating tensors."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from src import preprocessing
from src.errors import ImageTooSmallError
from src.model import CRadioModel


@pytest.mark.parametrize("force_pil", [False, True])
def test_cpu_decoding_and_pil_override_do_not_import_native_codec(tmp_path, force_pil):
    # A fresh interpreter must be able to import the service's preprocessing
    # module and decode real PNGs without loading the native codec library.
    script = """
import builtins
import io
import os
original_import = builtins.__import__
def import_without_codec(name, globals=None, locals=None, fromlist=(), level=0):
    if name == 'nvidia.nvimgcodec' or (name == 'nvidia' and 'nvimgcodec' in (fromlist or ())):
        raise AssertionError('Native codec import attempted')
    return original_import(name, globals, locals, fromlist, level)
builtins.__import__ = import_without_codec
from PIL import Image
import torch
from src.preprocessing import decode_bytes_to_tensor
buffer = io.BytesIO()
Image.new('RGB', (32, 16), (255, 0, 0)).save(buffer, format='PNG')
content = buffer.getvalue()
single = decode_bytes_to_tensor(content, device='cpu')
batch = decode_bytes_to_tensor([content, content], device='cpu')
assert single.shape == (3, 16, 32) and single.device.type == 'cpu'
assert torch.equal(single[0], torch.ones((16, 32)))
assert torch.equal(single[1:], torch.zeros((2, 16, 32)))
assert len(batch) == 2 and all(torch.equal(item, single) for item in batch)
if 'USE_PIL' in os.environ:
    # The explicit PIL override also bypasses the codec for a non-CPU target.
    # Meta tensors exercise dispatch without requiring a GPU in this test.
    assert decode_bytes_to_tensor(content, device='meta').device.type == 'meta'
    assert all(t.device.type == 'meta' for t in decode_bytes_to_tensor([content], device='meta'))
"""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    environment.pop("USE_PIL", None)
    if force_pil:
        environment["USE_PIL"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=environment,
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("height,width", [(1, 32), (32, 1), (15, 32), (32, 15)])
def test_sub_patch_images_fail_before_resize(height, width):
    inputs = torch.zeros((3, height, width))
    with patch("torch.nn.functional.interpolate") as interpolate:
        with pytest.raises(ImageTooSmallError):
            preprocessing.preprocess_tensor(inputs)
        with pytest.raises(ImageTooSmallError):
            preprocessing.preprocess_tensor(inputs, target_size=(32, 32))
        interpolate.assert_not_called()


def test_budget_cannot_force_a_short_edge_back_up_to_one_patch():
    with patch("torch.nn.functional.interpolate") as interpolate:
        with pytest.raises(ImageTooSmallError):
            preprocessing.preprocess_tensor(torch.zeros((3, 16, 2000)), max_pixels=256)
        with pytest.raises(ImageTooSmallError):
            preprocessing.create_pyramid_patches_batched(
                torch.zeros((3, 16, 1024)), [[1, 2]], max_pixels=256
            )
        interpolate.assert_not_called()


def test_valid_base_sizes_keep_floor_alignment_and_never_upsample():
    for width, height, expected in [
        (16, 16, (16, 16)),
        (31, 33, (16, 32)),
        (512, 768, (416, 624)),
    ]:
        actual = preprocessing.compute_target_dimensions(width, height)
        assert actual == expected
        assert actual[0] <= width and actual[1] <= height
        assert actual[0] * actual[1] <= preprocessing.DEFAULT_MAX_PIXELS


@pytest.mark.parametrize("height,width", [(32, 32), (32, 64), (32, 80), (128, 256)])
def test_local_minimum_preserves_existing_bilinear_pixels(height, width):
    inputs = torch.linspace(0, 1, 3 * height * width).reshape(1, 3, height, width)
    expected = torch.nn.functional.interpolate(
        inputs,
        size=(384, int(width * 384 / height) // 16 * 16),
        mode="bilinear",
        align_corners=False,
    )
    actual = preprocessing.ensure_minimum_model_input(
        inputs, minimum=384, max_inference_pixels=1024 * 1024
    )
    assert torch.equal(actual, expected)


def test_local_final_area_boundary_does_not_change_accepted_input():
    inputs = torch.empty((1, 3, 1024, 1024), device="meta")
    assert (
        preprocessing.ensure_minimum_model_input(
            inputs, minimum=384, max_inference_pixels=1024 * 1024
        )
        is inputs
    )


def test_base_profile_does_not_apply_the_local_final_area_limit():
    model = CRadioModel(device="cpu", model_version="c-radio_v4-h")
    model.is_loaded = True
    model.model = Mock(
        adaptors={"siglip2-g": object()},
        return_value={"siglip2-g": SimpleNamespace(summary=torch.ones((1, 1536)))},
    )
    inputs = torch.zeros((1, 3, 768, 2048))
    with patch("src.preprocessing.ensure_minimum_model_input") as local_resize:
        result = model.encode_images(inputs)
        local_resize.assert_not_called()
    model.model.assert_called_once_with(inputs)
    assert result.shape == (1, 1536)
