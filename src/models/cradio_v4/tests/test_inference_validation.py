# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the HTTP contract and real CPU image decoding without model weights."""

import base64
import importlib.util
import io
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from src import inference
from src.errors import ErrorCode, ValidationError
from src.local_assets import LOCAL_MODEL_ID, LOCAL_PROFILE_VERSION
from src.profiles import AV_PROFILE, PROFILE


class CpuModelStub:
    """Keep model execution synthetic while exercising the real request path."""

    device = torch.device("cpu")
    is_loaded = True

    def __init__(self, profile):
        self.profile = profile
        self.default_adaptor = profile.default_adaptor
        self.available_adaptors = list(profile.adaptors)
        self.EMBEDDING_DIM = profile.embedding_dim
        self.image_batches = []
        self.text_batches = []

    def _resolve_adaptor(self, name):
        name = name or self.default_adaptor
        if name not in self.available_adaptors:
            raise ValueError(f"Unsupported adaptor {name}")
        return name

    def embeddings(self, count):
        assert torch.is_inference_mode_enabled()
        values = torch.ones(count, self.EMBEDDING_DIM)
        return torch.nn.functional.normalize(values, dim=-1)

    def encode_images(self, images, adaptor_name=None):
        self._resolve_adaptor(adaptor_name)
        assert images.device.type == "cpu"
        assert images.dtype == torch.float32
        self.image_batches.append(images.clone())
        return self.embeddings(len(images))

    def encode_text(self, texts, adaptor_name=None):
        self._resolve_adaptor(adaptor_name)
        self.text_batches.append(texts)
        return self.embeddings(len(texts))


@pytest.fixture(params=["base", "local"])
def cpu_api(request, monkeypatch):
    profile = PROFILE
    if request.param == "local":
        profile = replace(
            PROFILE,
            version=LOCAL_PROFILE_VERSION,
            model_id=LOCAL_MODEL_ID,
            embedding_dim=512,
            min_input_dimension=384,
            local_assets=True,
            model_revision="local-sha256:" + "a" * 64,
        )
    model = CpuModelStub(profile)
    monkeypatch.setenv("MODEL_VERSION", PROFILE.version)
    monkeypatch.delenv("USE_PIL", raising=False)
    monkeypatch.setattr(inference, "model", model)
    monkeypatch.setattr(
        torch.amp,
        "autocast",
        Mock(side_effect=AssertionError("CPU requests must not enter CUDA autocast")),
    )
    return TestClient(inference.app), model


def png_data_uri():
    output = io.BytesIO()
    Image.new("RGB", (48, 32), (64, 128, 192)).save(output, format="PNG")
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode()


@pytest.mark.parametrize("request_type", ["query", "bulk_image"])
@pytest.mark.parametrize(
    "bad_image",
    [
        "data:image/png;base64",
        "data:image/png;base64,a",
        "data:image/png;base64,bm90IGFuIGltYWdl",
    ],
    ids=["malformed-uri", "bad-base64", "invalid-image-bytes"],
)
def test_bad_images_return_decode_validation_error(cpu_api, request_type, bad_image):
    client, model = cpu_api
    response = client.post(
        "/v1/embeddings",
        json={
            "model": model.profile.model_id,
            "input": bad_image if request_type == "query" else [bad_image],
            "request_type": request_type,
        },
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "IMAGE_DECODE_ERROR"
    assert model.image_batches == model.text_batches == []


@pytest.mark.parametrize(
    "request_type,is_image",
    [("query", False), ("bulk_text", False), ("query", True), ("bulk_image", True)],
)
def test_cpu_requests_decode_and_infer_without_cuda(cpu_api, request_type, is_image):
    client, model = cpu_api
    value = png_data_uri() if is_image else "a red car"
    count = 1 if request_type == "query" else 2
    response = client.post(
        "/v1/embeddings",
        json={
            "model": model.profile.model_id,
            "input": value if count == 1 else [value, value],
            "request_type": request_type,
            "adaptor": "siglip2-g",
            "pyramid": [[1, 1], [2, 2]] if is_image else None,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model"] == model.profile.model_id
    assert body["model_revision"] == model.profile.model_revision
    assert body["text_model_revision"] == model.profile.text_model_revision
    assert body["adaptor"] == "siglip2-g"
    assert body["embedding_dim"] == model.EMBEDDING_DIM
    assert len(body["data"]) == count * (5 if is_image else 1)
    vectors = torch.tensor([entry["embedding"] for entry in body["data"]])
    assert vectors.shape[1] == model.EMBEDDING_DIM
    assert torch.allclose(vectors.norm(dim=-1), torch.ones(len(vectors)))
    if is_image:
        assert body["usage"]["num_images"] == count
        assert body["usage"]["num_patches"] == count * 5
        assert [len(batch) for batch in model.image_batches] == [count, count * 4]
        assert model.image_batches[0].shape[-2:] == (32, 48)
        assert torch.allclose(
            model.image_batches[0][0, :, 0, 0],
            torch.tensor([64, 128, 192], dtype=torch.float32) / 255,
        )
        assert model.text_batches == []
    else:
        assert model.text_batches == [[value] * count]
        assert model.image_batches == []


def test_schema_only_advertises_supported_adaptor(cpu_api):
    client, model = cpu_api
    schema = client.get("/openapi.json").json()
    assert schema["components"]["schemas"]["AdaptorName"]["enum"] == ["siglip2-g"]
    response = client.post(
        "/v1/embeddings",
        json={"model": model.profile.model_id, "input": "cat", "adaptor": "clip"},
    )
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "adaptor"]
    assert model.image_batches == model.text_batches == []


def test_metadata_reports_resolved_cpu_device(cpu_api, monkeypatch):
    client, _ = cpu_api
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert client.get("/v1/metadata").json()["runtime"] == "cpu"


@pytest.mark.parametrize("request_type", ["query", "bulk_image"])
def test_model_input_validation_keeps_its_400_contract(
    cpu_api, monkeypatch, request_type
):
    client, model = cpu_api
    monkeypatch.setattr(
        model,
        "encode_images",
        Mock(
            side_effect=ValidationError(
                "Final model input exceeds its pixel limit",
                code=ErrorCode.IMAGE_TOO_LARGE,
            )
        ),
    )
    image = png_data_uri()
    response = client.post(
        "/v1/embeddings",
        json={
            "model": model.profile.model_id,
            "input": image if request_type == "query" else [image],
            "request_type": request_type,
        },
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "IMAGE_TOO_LARGE"


@pytest.mark.parametrize("device", ["cuda", "cuda:1"])
def test_cuda_models_keep_float16_autocast(monkeypatch, device):
    model = CpuModelStub(PROFILE)
    model.device = device
    monkeypatch.setattr(inference, "model", model)
    autocast = Mock(return_value=nullcontext())
    monkeypatch.setattr(torch.amp, "autocast", autocast)
    with inference.model_autocast():
        pass
    autocast.assert_called_once_with(device_type="cuda", dtype=torch.float16)


@pytest.mark.parametrize("profile", [PROFILE, AV_PROFILE], ids=["base", "av"])
def test_service_smoke_helper_matches_real_http_validation(monkeypatch, profile):
    path = Path(__file__).resolve().parents[1] / "scripts/smoke_v4_service.py"
    spec = importlib.util.spec_from_file_location("smoke_v4_service", path)
    smoke_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke_module)
    monkeypatch.setenv("MODEL_VERSION", profile.version)
    monkeypatch.setattr(inference, "model", CpuModelStub(profile))
    client = TestClient(inference.app)

    def request(base_url, path, payload=None):
        assert base_url == "http://testserver"
        response = client.request(
            "GET" if payload is None else "POST", path, json=payload
        )
        return response.status_code, response.json()

    monkeypatch.setattr(smoke_module, "request", request)
    result = smoke_module.smoke("http://testserver", profile.version)
    assert result["profile"] == profile.version
    assert result["cases"]["text_query"]["dimension"] == profile.embedding_dim
    assert result["cases"]["wrong_model"] == {"status": 400}
    assert result["cases"]["wrong_adaptor"] == {"status": 422}
    assert result["cases"]["image_pyramid"]["count"] == 5
    assert len(result["cases"]) == 7
    other_profile = AV_PROFILE if profile is PROFILE else PROFILE
    with pytest.raises(AssertionError):
        smoke_module.smoke("http://testserver", other_profile.version)
