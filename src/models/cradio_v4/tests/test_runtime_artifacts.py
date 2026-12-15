# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runtime provenance checks must bind metadata to the actual loaded files."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from src import artifacts


@pytest.mark.parametrize("published_av", [False, True])
def test_runtime_verifier_rejects_model_source_and_text_swaps(
    tmp_path, monkeypatch, published_av
):
    from src.profiles import AV_CHECKPOINT, AV_PCA, AV_PROFILE

    config = tmp_path / "config"
    config.mkdir()
    weight = tmp_path / "weights.pth"
    source = tmp_path / "radio"
    source.mkdir()
    hub = tmp_path / "hub"
    repo = hub / "models--google--siglip2-giant-opt-patch16-384"
    revision = "text-revision"
    snapshot = repo / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (repo / "refs").mkdir()
    (repo / "refs/main").write_text(revision)
    weight.write_bytes(b"v4 weights")
    pca = tmp_path / AV_PCA
    pca.parent.mkdir(parents=True)
    pca.write_bytes(b"pinned PCA")
    (source / "hubconf.py").write_bytes(b"pinned source")
    text = snapshot / "model-00001-of-00002.safetensors"
    text.write_bytes(b"pinned text")

    def digest(value):
        return hashlib.sha256(value).hexdigest()

    (tmp_path / "model-manifest.json").write_text(
        json.dumps(
            {
                "model_revision": "model-revision",
                "av_model_revision": "model-revision",
                "source": {"revision": "radio-revision"},
                "text_model_revision": revision,
                "artifacts": [
                    {
                        "path": (
                            AV_CHECKPOINT
                            if published_av
                            else "models/c-radio_v4-h_half.pth.tar"
                        ),
                        "sha256": digest(b"v4 weights"),
                    },
                    {"path": AV_PCA, "sha256": digest(b"pinned PCA")},
                    {
                        "path": "models/huggingface/hub/models--google--siglip2-giant-opt-patch16-384/snapshots/text-revision/model-00001-of-00002.safetensors",
                        "sha256": digest(b"pinned text"),
                    },
                ],
            }
        )
    )
    (config / "radio-source-files.json").write_text(
        json.dumps({"hubconf.py": digest(b"pinned source")})
    )
    monkeypatch.setattr(artifacts, "INSTALL_ROOT", tmp_path)
    profile = SimpleNamespace(
        version=AV_PROFILE.version if published_av else "c-radio_v4-h",
        model_revision="model-revision",
        radio_revision="radio-revision",
        text_model_revision=revision,
    )
    monkeypatch.setattr(artifacts, "get_profile", lambda: profile)
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    artifacts.verify_v4_runtime(weight, source)
    assert artifacts.os.environ["HF_HUB_OFFLINE"] == "1"
    assert artifacts.os.environ["TRANSFORMERS_OFFLINE"] == "1"

    profile.model_revision = "wrong-revision"
    with pytest.raises(ValueError, match="profile does not match"):
        artifacts.verify_v4_runtime(weight, source)
    profile.model_revision = "model-revision"

    for path, replacement in [
        (weight, b"v3 weights"),
        (source / "hubconf.py", b"other code"),
        (text, b"other text"),
    ]:
        original = path.read_bytes()
        path.write_bytes(replacement)
        with pytest.raises(ValueError, match="SHA256 mismatch"):
            artifacts.verify_v4_runtime(weight, source)
        path.write_bytes(original)
    if published_av:
        pca.write_bytes(b"other PCA")
        with pytest.raises(ValueError, match="SHA256 mismatch"):
            artifacts.verify_v4_runtime(weight, source)
        pca.write_bytes(b"pinned PCA")
    # Transformers prefers an available single-file checkpoint over a shard
    # index. An extra, unverified weight file must never shadow pinned weights.
    for extra_name in ("model.safetensors", "pytorch_model.bin", "other-config.json"):
        extra = snapshot / extra_name
        extra.write_bytes(b"unverified shadow artifact")
        with pytest.raises(ValueError, match="snapshot contains"):
            artifacts.verify_v4_runtime(weight, source)
        extra.unlink()
    (source / "injected.py").write_text("unexpected source")
    with pytest.raises(ValueError, match="unexpected Python"):
        artifacts.verify_v4_runtime(weight, source)
    (source / "injected.py").unlink()
    (repo / "refs/main").write_text("other-revision")
    with pytest.raises(ValueError, match="pinned SigLIP2"):
        artifacts.verify_v4_runtime(weight, source)
