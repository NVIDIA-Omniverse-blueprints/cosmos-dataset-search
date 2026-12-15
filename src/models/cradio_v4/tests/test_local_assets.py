# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local model receipts, PCA math and preprocessing fail closed without real weights."""

import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from src import artifacts
from src.errors import ErrorCode, ValidationError
from src.local_assets import (
    CHECKPOINT_FILENAME,
    LOCAL_MODEL_ID,
    LOCAL_PROFILE_VERSION,
    MANIFEST_FILENAME,
    PCA_FILENAME,
    RECIPE,
    build_local_manifest,
    load_local_manifest,
    local_model_revision,
    validate_local_manifest,
)
from src.model import CRadioModel, fold_pca_heads, load_pca_eigenvectors
from src.profiles import PROFILE, _local_profile, get_profile

from src import preprocessing


def asset_record(path):
    return {
        "path": path.name,
        "size": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def write_receipt(directory, pca=True):
    checkpoint = directory / CHECKPOINT_FILENAME
    checkpoint.write_bytes(b"test-only checkpoint bytes; not an inference model")
    pca_record = None
    if pca:
        matrix = np.zeros((1536, 514), dtype=np.float32)
        matrix[:514] = np.eye(514, dtype=np.float32)
        np.save(directory / PCA_FILENAME, matrix)
        pca_record = asset_record(directory / PCA_FILENAME)
    receipt = build_local_manifest(asset_record(checkpoint), pca_record)
    (directory / MANIFEST_FILENAME).write_text(json.dumps(receipt))
    return receipt


@pytest.fixture
def local_directory(tmp_path, monkeypatch):
    write_receipt(tmp_path)
    monkeypatch.setenv("CRADIO_V4_LOCAL_ASSETS", str(tmp_path))
    monkeypatch.setenv("MODEL_VERSION", LOCAL_PROFILE_VERSION)
    _local_profile.cache_clear()
    yield tmp_path
    _local_profile.cache_clear()


def test_revision_has_shared_golden_value_and_changes_with_each_asset():
    checkpoint = {"path": CHECKPOINT_FILENAME, "size": 1, "sha256": "a" * 64}
    pca = {"path": PCA_FILENAME, "size": 2, "sha256": "b" * 64}
    actual = local_model_revision(checkpoint, pca)
    assert (
        actual
        == "local-sha256:ee2dc43893dd34f4c066ecbe3ca7a06b1a2c3568bf65e13790b93d88d417375f"
    )
    assert actual != local_model_revision({**checkpoint, "sha256": "c" * 64}, pca)
    assert actual != local_model_revision(checkpoint, {**pca, "sha256": "c" * 64})
    bad_recipe = build_local_manifest(checkpoint, pca)
    bad_recipe["recipe"] = RECIPE + "-different"
    with pytest.raises(ValueError, match="recipe"):
        validate_local_manifest(bad_recipe)


def test_checkpoint_only_receipt_is_preparation_not_serving(tmp_path, monkeypatch):
    receipt = write_receipt(tmp_path, pca=False)
    assert load_local_manifest(tmp_path, require_complete=False) == receipt
    assert receipt["model_revision"] is None
    monkeypatch.setenv("CRADIO_V4_LOCAL_ASSETS", str(tmp_path))
    with patch("torch.hub.load") as hub:
        with pytest.raises(ValueError, match="requires eigenvectors.npy"):
            CRadioModel(model_version=LOCAL_PROFILE_VERSION)
        hub.assert_not_called()


@pytest.mark.parametrize("field", ["checkpoint", "pca"])
def test_assets_are_verified_before_hub_load(local_directory, field):
    filename = CHECKPOINT_FILENAME if field == "checkpoint" else PCA_FILENAME
    path = local_directory / filename
    content = bytearray(path.read_bytes())
    content[-1] ^= 1
    path.write_bytes(content)
    with patch("torch.hub.load") as hub:
        with pytest.raises(ValueError, match="SHA256 mismatch"):
            CRadioModel()
        hub.assert_not_called()


@pytest.mark.parametrize(
    "mutation,message",
    [
        (lambda m: m.update(schema_version=True), "schema"),
        (lambda m: m.update(profile="c-radio_v4-h"), "profile"),
        (lambda m: m["checkpoint"].update(path="../weights.pth"), "canonical"),
        (lambda m: m["pca"].update(path="/tmp/eigenvectors.npy"), "canonical"),
        (lambda m: m["checkpoint"].update(size=True), "positive integer"),
        (lambda m: m["pca"].update(sha256="f" * 63), "SHA256"),
        (lambda m: m.update(model_revision="local-sha256:" + "0" * 64), "revision"),
    ],
)
def test_receipt_rejects_invalid_metadata(local_directory, mutation, message):
    path = local_directory / MANIFEST_FILENAME
    receipt = json.loads(path.read_text())
    mutation(receipt)
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match=message):
        load_local_manifest(local_directory)


def test_local_asset_symlink_is_rejected(local_directory):
    checkpoint = local_directory / CHECKPOINT_FILENAME
    moved = local_directory / "other-checkpoint"
    checkpoint.rename(moved)
    checkpoint.symlink_to(moved)
    with pytest.raises(ValueError, match="regular local asset"):
        load_local_manifest(local_directory)


def test_base_profile_ignores_local_assets_and_keeps_original_contract(local_directory):
    base = get_profile("c-radio_v4-h")
    assert base is PROFILE
    assert base.embedding_dim == 1536 and base.min_input_dimension == 0
    assert base.max_inference_pixels is None
    assert base.model_revision == "0057b339059c0b9e1b4ba996f975410ebbfdfcc8"
    local = get_profile()
    assert local.model_id == LOCAL_MODEL_ID
    assert local.embedding_dim == 512 and local.min_input_dimension == 384
    assert local.max_inference_pixels == 1024 * 1024
    assert local.model_revision.startswith("local-sha256:")
    model = CRadioModel()
    assert model.model_path == local_directory / CHECKPOINT_FILENAME
    assert model.EMBEDDING_DIM == 512


@pytest.mark.parametrize(
    "kind", ["wrong_rows", "few_columns", "nan", "complex", "overflow"]
)
def test_invalid_pca_fails_before_hub_execution(local_directory, monkeypatch, kind):
    shapes = {"wrong_rows": (3, 512), "few_columns": (1536, 511)}
    matrix = np.zeros(shapes.get(kind, (1536, 512)), dtype=np.float64)
    if kind == "nan":
        matrix[0, 0] = np.nan
    if kind == "overflow":
        matrix[0, 0] = 1e300
    if kind == "complex":
        matrix = matrix.astype(np.complex64)
    np.save(local_directory / PCA_FILENAME, matrix)
    receipt = build_local_manifest(
        asset_record(local_directory / CHECKPOINT_FILENAME),
        asset_record(local_directory / PCA_FILENAME),
    )
    (local_directory / MANIFEST_FILENAME).write_text(json.dumps(receipt))
    model = CRadioModel()
    monkeypatch.setattr("src.model.verify_v4_runtime", lambda *a, **kw: None)
    with patch("torch.hub.load") as hub:
        with pytest.raises(ValueError, match="PCA"):
            model.load()
        hub.assert_not_called()


def toy_adaptor(rows=3, columns=2):
    image = torch.nn.Linear(columns, rows, bias=True).half()
    text = torch.nn.Linear(columns, rows, bias=True).half()
    with torch.no_grad():
        image.weight.copy_(torch.arange(rows * columns).reshape(rows, columns) / 7)
        image.bias.copy_(torch.arange(rows) / 3)
        text.weight.copy_(image.weight + 0.5)
        text.bias.copy_(image.bias - 0.25)
    return SimpleNamespace(
        head_mlp=SimpleNamespace(final=[None, None, image]),
        text_model=SimpleNamespace(head=text),
    )


def test_fold_uses_both_weights_and_biases_fp32_then_preserves_layer_dtype():
    adaptor = toy_adaptor()
    eigenvectors = torch.arange(3 * 514, dtype=torch.float32).reshape(3, 514) / 800
    layers = (adaptor.head_mlp.final[2], adaptor.text_model.head)
    expected = [
        (
            (eigenvectors.T @ layer.weight.float()).half(),
            (eigenvectors.T @ layer.bias.float()).half(),
        )
        for layer in layers
    ]
    fold_pca_heads(adaptor, eigenvectors)
    for layer, (weight, bias) in zip(layers, expected):
        assert layer.weight.dtype == layer.bias.dtype == torch.float16
        assert torch.equal(layer.weight, weight)
        assert torch.equal(layer.bias, bias)
        assert layer.out_features == 514


def test_bad_second_head_does_not_partially_modify_first_head():
    adaptor = toy_adaptor()
    original = adaptor.head_mlp.final[2].weight.clone()
    adaptor.text_model.head = torch.nn.Linear(2, 4)
    with pytest.raises(ValueError, match="dimension"):
        fold_pca_heads(adaptor, torch.ones((3, 512)))
    assert torch.equal(adaptor.head_mlp.final[2].weight, original)


def test_truncation_occurs_before_normalization_for_both_modalities(local_directory):
    model = CRadioModel(device="cpu")
    model.is_loaded = True
    vectors = torch.cat((torch.ones((1, 512)), torch.full((1, 2), 1000.0)), dim=1)

    class Adaptor(torch.nn.Module):
        def tokenizer(self, texts):
            return torch.ones((len(texts), 2), dtype=torch.int64)

        def encode_text(self, tokens):
            return vectors.repeat(len(tokens), 1)

    class Radio(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.adaptors = torch.nn.ModuleDict({"siglip2-g": Adaptor()})

        def forward(self, images):
            assert images.shape[-2:] == (384, 768)
            return {
                "siglip2-g": SimpleNamespace(summary=vectors.repeat(len(images), 1))
            }

    model.model = Radio()
    image = model.encode_images(torch.zeros((1, 3, 32, 64)))
    text = model.encode_text(["a car"])
    expected = torch.full((1, 512), 1 / np.sqrt(512), dtype=torch.float32)
    assert image.shape == text.shape == (1, 512)
    assert torch.allclose(image, expected) and torch.allclose(text, expected)
    assert torch.allclose(image.norm(dim=-1), torch.ones(1))


def test_minimum_applies_after_max_pixels_and_keeps_base_resize_unchanged():
    inputs = torch.zeros((3, 200, 400))
    capped = preprocessing.preprocess_tensor(inputs, max_pixels=128 * 128)
    assert capped.shape[-2:] == (80, 176)
    local = preprocessing.ensure_minimum_model_input(capped.unsqueeze(0), 384)
    assert local.shape[-2:] == (384, 832)
    assert local.shape[-2] * local.shape[-1] > 128 * 128
    already_large = torch.zeros((1, 3, 384, 768))
    assert preprocessing.ensure_minimum_model_input(already_large, 384) is already_large


@pytest.mark.parametrize(
    "height,width,final_height,final_width",
    [(16, 16384, 384, 393216), (16384, 16, 393216, 384), (2048, 2048, 2048, 2048)],
)
def test_local_oversized_input_fails_before_resize_transfer_and_model(
    local_directory, height, width, final_height, final_width
):
    model = CRadioModel(device="cpu")
    model.device = "cuda"
    model.model = Mock(adaptors={"siglip2-g": object()})
    model.is_loaded = True
    inputs = torch.empty((1, 3, height, width), device="meta")
    with (
        patch("torch.nn.functional.interpolate") as interpolate,
        patch("torch.Tensor.to") as transfer,
    ):
        with pytest.raises(ValidationError) as caught:
            model.encode_images(inputs)
        assert caught.value.status_code == 400
        assert caught.value.code == ErrorCode.IMAGE_TOO_LARGE
        assert caught.value.details["final_height"] == final_height
        assert caught.value.details["final_width"] == final_width
        assert caught.value.details["max_inference_pixels"] == 1024 * 1024
        interpolate.assert_not_called()
        transfer.assert_not_called()
        model.model.assert_not_called()


def test_local_profile_still_checks_baked_weights_radio_and_text(
    local_directory, monkeypatch
):
    install = local_directory / "image"
    (install / "config").mkdir(parents=True)
    (install / "models").mkdir()
    base_weights = install / "models/c-radio_v4-h_half.pth.tar"
    base_weights.write_bytes(b"pinned base weights")
    radio = install / "radio"
    radio.mkdir()
    source = radio / "hubconf.py"
    source.write_bytes(b"pinned RADIO source")
    hub = install / "hub"
    repo = hub / "models--google--siglip2-giant-opt-patch16-384"
    snapshot = repo / "snapshots" / PROFILE.text_model_revision
    snapshot.mkdir(parents=True)
    (repo / "refs").mkdir()
    (repo / "refs/main").write_text(PROFILE.text_model_revision)
    text = snapshot / "weights.safetensors"
    text.write_bytes(b"pinned text weights")
    prefix = "models/huggingface/hub/models--google--siglip2-giant-opt-patch16-384/snapshots/"
    manifest = {
        "model_revision": PROFILE.model_revision,
        "source": {"revision": PROFILE.radio_revision},
        "text_model_revision": PROFILE.text_model_revision,
        "artifacts": [
            {
                "path": "models/c-radio_v4-h_half.pth.tar",
                "sha256": asset_record(base_weights)["sha256"],
            },
            {
                "path": prefix + PROFILE.text_model_revision + "/weights.safetensors",
                "sha256": asset_record(text)["sha256"],
            },
        ],
    }
    (install / "model-manifest.json").write_text(json.dumps(manifest))
    (install / "config/radio-source-files.json").write_text(
        json.dumps({"hubconf.py": asset_record(source)["sha256"]})
    )
    monkeypatch.setattr(artifacts, "INSTALL_ROOT", install)
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    checkpoint = local_directory / CHECKPOINT_FILENAME
    artifacts.verify_v4_runtime(checkpoint, radio)
    for asset in (base_weights, source, text):
        content = asset.read_bytes()
        asset.write_bytes(b"changed")
        with pytest.raises(ValueError, match="SHA256 mismatch"):
            artifacts.verify_v4_runtime(checkpoint, radio)
        asset.write_bytes(content)
    with pytest.raises(ValueError, match="must come from"):
        artifacts.verify_v4_runtime(base_weights, radio)


def test_loader_uses_local_checkpoint_and_folds_before_final_cast(
    local_directory, monkeypatch
):
    model = CRadioModel(device="cpu")
    image_head = torch.nn.Linear(2, 1536)
    text_head = torch.nn.Linear(2, 1536)
    adaptor = torch.nn.Module()
    adaptor.head_mlp = torch.nn.Module()
    adaptor.head_mlp.final = torch.nn.Sequential(
        torch.nn.Identity(), torch.nn.Identity(), image_head
    )
    adaptor.text_model = torch.nn.Module()
    adaptor.text_model.head = text_head

    class Radio(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.adaptors = torch.nn.ModuleDict({"siglip2-g": adaptor})
            self.input_conditioner = SimpleNamespace(dtype=None)
            self.final_cast = False

        def to(self, *args, **kwargs):
            assert image_head.weight.shape == text_head.weight.shape == (514, 2)
            self.final_cast = True
            return super().to(*args, **kwargs)

    radio = Radio()
    monkeypatch.setattr("src.model.verify_v4_runtime", lambda *a, **kw: None)
    with patch("torch.hub.load", return_value=radio) as hub:
        model.load()
    assert hub.call_args.kwargs["version"] == str(local_directory / CHECKPOINT_FILENAME)
    assert hub.call_args.kwargs["source"] == "local"
    assert hub.call_args.kwargs["adaptor_names"] == ["siglip2-g"]
    assert radio.final_cast and model.is_loaded and not radio.training
    assert radio.input_conditioner.dtype == torch.float32
