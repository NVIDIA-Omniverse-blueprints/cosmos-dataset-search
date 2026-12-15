# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests; inference weights and GPU hardware are validated separately."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from src.data_models import EmbeddingsRequest
from src.model import CRadioModel

from src import inference


class StubAdaptor(torch.nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.dimension = dimension

    def tokenizer(self, texts):
        return torch.ones((len(texts), 2), dtype=torch.int64)

    def encode_text(self, tokens):
        return torch.full((len(tokens), self.dimension), 2.0)


class StubRadio(torch.nn.Module):
    def __init__(self, adaptors):
        super().__init__()
        self.adaptors = torch.nn.ModuleDict(
            {name: StubAdaptor(dimension) for name, dimension in adaptors.items()}
        )

    def forward(self, images):
        return {
            name: SimpleNamespace(
                summary=torch.full((len(images), adaptor.dimension), 2.0)
            )
            for name, adaptor in self.adaptors.items()
        }


def loaded_v4():
    model = CRadioModel(device="cpu", model_version="c-radio_v4-h")
    model.model = StubRadio({"siglip2-g": 1536})
    model.is_loaded = True
    return model


def test_v4_explicit_profile_defaults(monkeypatch):
    monkeypatch.setenv("MODEL_VERSION", "c-radio_v4-h")
    model = loaded_v4()
    request = EmbeddingsRequest(input="cat")
    assert model.default_adaptor == "siglip2-g"
    assert model.available_adaptors == ["siglip2-g"]
    assert request.model == "nvidia/c-radio-v4-h"
    assert request.max_pixels == 512 * 512
    with pytest.raises(ValueError, match="Unsupported adaptor"):
        CRadioModel(model_version="c-radio_v4-h", default_adaptor="clip")
    monkeypatch.delenv("MODEL_VERSION")
    assert EmbeddingsRequest(input="cat").model == "nvidia/c-radio-v4-h"
    with pytest.raises(ValueError, match="Unsupported MODEL_VERSION"):
        CRadioModel(model_version="c-radio_v3-h")


def test_v4_images_and_text_share_normalized_dimension():
    model = loaded_v4()
    image = model.encode_images(torch.zeros((2, 3, 32, 32)))
    text = model.encode_text(["cat", "dog"])
    assert image.shape == text.shape == (2, 1536)
    assert torch.isfinite(image).all() and torch.isfinite(text).all()
    assert torch.allclose(image.norm(dim=-1), torch.ones(2))
    assert torch.allclose(text.norm(dim=-1), torch.ones(2))


def test_published_av_identity_and_normalized_pca_outputs(monkeypatch):
    from src.profiles import AV_CHECKPOINT, AV_PCA, AV_PROFILE

    monkeypatch.delenv("MODEL_PATH", raising=False)
    monkeypatch.delenv("CRADIO_V4_LOCAL_ASSETS", raising=False)
    monkeypatch.setenv("MODEL_VERSION", AV_PROFILE.version)
    model = CRadioModel(device="cpu")
    assert str(model.model_path).endswith(AV_CHECKPOINT)
    assert str(model.pca_path).endswith(AV_PCA)
    assert EmbeddingsRequest(input="car").model == "nvidia/c-radio-v4-h-av"
    model.model = StubRadio({"siglip2-g": 1536})
    model.is_loaded = True
    vectors = model.encode_text(["car", "boat"])
    assert vectors.shape == (2, 512)
    assert torch.allclose(vectors.norm(dim=-1), torch.ones(2))
    monkeypatch.setattr(inference, "model", model)
    client = TestClient(inference.app)
    metadata = client.get("/v1/metadata").json()
    assert metadata["model"] == AV_PROFILE.model_id
    assert metadata["model_revision"] == AV_PROFILE.model_revision
    assert metadata["embedding_dim"] == 512
    response = client.post("/v1/embeddings", json={"input": "car"})
    assert response.status_code == 200
    assert len(response.json()["data"][0]["embedding"]) == 512
    assert (
        client.post(
            "/v1/embeddings", json={"input": "car", "model": "nvidia/c-radio-v4-h"}
        ).status_code
        == 400
    )


def test_published_av_load_folds_both_heads_before_normalizing(tmp_path, monkeypatch):
    from src.profiles import AV_PCA, AV_PROFILE

    monkeypatch.delenv("CRADIO_V4_LOCAL_ASSETS", raising=False)
    checkpoint = tmp_path / "checkpoint.pth"
    checkpoint.write_bytes(b"test fixture, not inference weights")
    model = CRadioModel(
        device="cpu", model_version=AV_PROFILE.version, model_path=str(checkpoint)
    )
    assert str(model.pca_path).endswith(AV_PCA)
    model.pca_path = tmp_path / "eigenvectors.npy"
    pca = np.zeros((1536, 512), dtype=np.float32)
    pca[0, 0], pca[1, 0] = 2, -1
    pca[1, 1], pca[2, 1], pca[2, 2] = 3, 0.5, 4
    np.save(model.pca_path, pca)
    inputs = torch.tensor([[1.0, 2.0]])

    class ProjectedAdaptor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head_mlp = torch.nn.Module()
            self.head_mlp.final = torch.nn.Sequential(
                torch.nn.Identity(), torch.nn.Identity(), torch.nn.Linear(2, 1536)
            )
            self.text_model = torch.nn.Module()
            self.text_model.head = torch.nn.Linear(2, 1536)
            with torch.no_grad():
                image_head, text_head = self.head_mlp.final[2], self.text_model.head
                for head in (image_head, text_head):
                    head.weight.zero_()
                    head.bias.zero_()
                image_head.weight[:3] = torch.tensor([[1, 2], [-1, 3], [4, -2]])
                image_head.bias[:3] = torch.tensor([0.5, 1, -2])
                text_head.weight[:3] = torch.tensor([[2, 1], [3, -1], [-2, 4]])
                text_head.bias[:3] = torch.tensor([1, -1, 0.5])

        def tokenizer(self, texts):
            return inputs.repeat(len(texts), 1)

        def encode_text(self, tokens):
            return self.text_model.head(tokens)

    class ProjectedRadio(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.adaptors = torch.nn.ModuleDict({"siglip2-g": ProjectedAdaptor()})
            self.input_conditioner = SimpleNamespace(dtype=None)

        def forward(self, images):
            head = self.adaptors["siglip2-g"].head_mlp.final[2]
            return {
                "siglip2-g": SimpleNamespace(
                    summary=head(inputs.repeat(len(images), 1))
                )
            }

    radio = ProjectedRadio()
    monkeypatch.setattr("src.model.verify_v4_runtime", lambda *args, **kwargs: None)
    with patch("torch.hub.load", return_value=radio) as hub:
        model.load()
    assert hub.call_args.kwargs["version"] == str(checkpoint)
    assert hub.call_args.kwargs["source"] == "local"
    adaptor = radio.adaptors["siglip2-g"]
    expected_image, expected_text = torch.zeros((1, 512)), torch.zeros((1, 512))
    expected_image[0, :3] = torch.tensor([5, 17, -8])
    expected_text[0, :3] = torch.tensor([10, 3.25, 26])
    # Assert the nonidentity projection before normalization can hide scale errors.
    assert torch.equal(adaptor.head_mlp.final[2](inputs), expected_image)
    assert torch.equal(adaptor.encode_text(inputs), expected_text)
    assert torch.allclose(
        model.encode_images(torch.zeros((1, 3, 384, 384))),
        torch.nn.functional.normalize(expected_image, dim=-1),
    )
    assert torch.allclose(
        model.encode_text(["car"]),
        torch.nn.functional.normalize(expected_text, dim=-1),
    )


@pytest.mark.parametrize("fill", [0.0, float("nan"), float("inf")])
def test_v4_rejects_bad_embeddings(fill):
    model = loaded_v4()
    with pytest.raises(RuntimeError, match="non-finite or zero"):
        model._validate_embedding(torch.full((1, 1536), fill), 1)


@pytest.mark.parametrize("shape", [(1, 1024), (2, 1536), (1536,)])
def test_v4_rejects_wrong_dimensions_or_batch(shape):
    with pytest.raises(RuntimeError, match="Expected"):
        loaded_v4()._validate_embedding(torch.ones(shape), 1)


def test_v4_requires_adaptor_output():
    model = loaded_v4()
    model.model.forward = lambda images: {
        "backbone": SimpleNamespace(summary=torch.ones(1, 1536))
    }
    with pytest.raises(RuntimeError, match="Missing required"):
        model.encode_images(torch.zeros((1, 3, 32, 32)))


def test_v4_loading_requires_local_verified_inputs(tmp_path, monkeypatch):
    monkeypatch.delenv("MODEL_PATH", raising=False)
    model = CRadioModel(
        model_version="c-radio_v4-h", model_path=str(tmp_path / "missing.pth")
    )
    with patch("torch.hub.load") as hub:
        with pytest.raises(FileNotFoundError, match="verified local weights"):
            model.load()
        hub.assert_not_called()


def test_v4_corrupt_artifacts_are_rejected_before_model_code_executes(tmp_path):
    weights = tmp_path / "weights.pth"
    weights.write_bytes(b"wrong checkpoint")
    model = CRadioModel(model_path=str(weights))
    with (
        patch("src.model.verify_v4_runtime", side_effect=ValueError("SHA256 mismatch")),
        patch("torch.hub.load") as hub,
    ):
        with pytest.raises(ValueError, match="SHA256 mismatch"):
            model.load()
        hub.assert_not_called()


def test_v4_api_identity_and_validation(monkeypatch):
    monkeypatch.setenv("MODEL_VERSION", "c-radio_v4-h")
    monkeypatch.setattr(inference, "model", loaded_v4())
    client = TestClient(inference.app)
    response = client.post(
        "/v1/embeddings", json={"input": ["cat", "dog"], "request_type": "bulk_text"}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["model"] == "nvidia/c-radio-v4-h"
    assert data["adaptor"] == "siglip2-g"
    assert data["embedding_dim"] == 1536
    assert data["model_revision"] == "0057b339059c0b9e1b4ba996f975410ebbfdfcc8"
    assert data["text_model_revision"] == "a713301b217d38485fb2204c808367d10bc3cc40"
    assert [item["index"] for item in data["data"]] == [0, 1]
    assert (
        client.post(
            "/v1/embeddings", json={"input": "cat", "model": "nvidia/c-radio-v3-h"}
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/v1/embeddings", json={"input": "cat", "adaptor": "clip"}
        ).status_code
        == 422
    )
    assert client.get("/v1/models/nvidia/c-radio-v4-h").status_code == 200
    assert client.get("/v1/models/nvidia/c-radio-v3-h").status_code == 404
    metadata = client.get("/v1/metadata").json()
    assert metadata["normalized"] is True
    assert metadata["adaptors"] == ["siglip2-g"]
