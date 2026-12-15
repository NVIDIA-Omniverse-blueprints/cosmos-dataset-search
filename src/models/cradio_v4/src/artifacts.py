# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the actual files behind v4 provenance before executing model code."""

import hashlib
import json
import os
from pathlib import Path

from .local_assets import CHECKPOINT_FILENAME, load_local_manifest
from .profiles import AV_CHECKPOINT, AV_PCA, AV_PROFILE, PROFILE, get_profile

INSTALL_ROOT = Path(__file__).resolve().parents[1]


def verify_file(path: Path, expected: str):
    if not path.is_file():
        raise ValueError(f"Missing pinned v4 artifact: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Pinned v4 artifact SHA256 mismatch: {path}")


def verify_v4_runtime(model_path: Path, radio_repo: Path, profile=None):
    manifest = json.loads((INSTALL_ROOT / "model-manifest.json").read_text())
    profile = profile or get_profile()
    local_assets = getattr(profile, "local_assets", False)
    published_av = getattr(profile, "version", None) == AV_PROFILE.version
    if (
        manifest.get("av_model_revision" if published_av else "model_revision")
        != (PROFILE.model_revision if local_assets else profile.model_revision)
        or manifest["source"]["revision"] != profile.radio_revision
        or manifest["text_model_revision"] != profile.text_model_revision
    ):
        raise ValueError("V4 serving profile does not match its artifact manifest")
    by_path = {item["path"]: item["sha256"] for item in manifest["artifacts"]}
    if local_assets:
        directory = Path(os.environ["CRADIO_V4_LOCAL_ASSETS"]).resolve()
        receipt = load_local_manifest(directory)
        if model_path.resolve() != directory / CHECKPOINT_FILENAME:
            raise ValueError(
                "Fine-tuned checkpoint must come from the local asset receipt"
            )
        if receipt["model_revision"] != profile.model_revision:
            raise ValueError(
                "Local model assets changed after profile selection; restart the service"
            )
        # Retain the base image's pinned checkpoint verification too. Selecting
        # a local profile never relaxes the identity of any baked model asset.
        verify_file(
            INSTALL_ROOT / "models/c-radio_v4-h_half.pth.tar",
            by_path["models/c-radio_v4-h_half.pth.tar"],
        )
    elif published_av:
        verify_file(model_path, by_path[AV_CHECKPOINT])
        verify_file(INSTALL_ROOT / AV_PCA, by_path[AV_PCA])
    else:
        verify_file(model_path, by_path["models/c-radio_v4-h_half.pth.tar"])
    source_files = json.loads(
        (INSTALL_ROOT / "config/radio-source-files.json").read_text()
    )
    for name, digest in source_files.items():
        verify_file(radio_repo / name, digest)
    expected_python = {name for name in source_files if name.endswith(".py")}
    actual_python = {
        str(path.relative_to(radio_repo)) for path in radio_repo.rglob("*.py")
    }
    if actual_python != expected_python:
        raise ValueError("Pinned RADIO source contains unexpected Python files")
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    hub = Path(
        os.environ.get(
            "HF_HUB_CACHE", os.environ.get("HUGGINGFACE_HUB_CACHE", hf_home / "hub")
        )
    )
    legacy_cache = os.environ.get("TRANSFORMERS_CACHE")
    if legacy_cache and Path(legacy_cache).resolve() != hub.resolve():
        raise ValueError("TRANSFORMERS_CACHE must match the verified v4 HF cache")
    repo = hub / "models--google--siglip2-giant-opt-patch16-384"
    revision = manifest["text_model_revision"]
    reference = repo / "refs/main"
    if not reference.is_file() or reference.read_text().strip() != revision:
        raise ValueError("V4 requires the pinned SigLIP2 text revision in its HF cache")
    snapshot = repo / "snapshots" / revision
    prefix = (
        "models/huggingface/hub/models--google--siglip2-giant-opt-patch16-384/"
        f"snapshots/{revision}/"
    )
    expected_snapshot_files = {
        name.removeprefix(prefix) for name in by_path if name.startswith(prefix)
    }
    actual_snapshot_files = {
        str(path.relative_to(snapshot))
        for path in snapshot.rglob("*")
        if path.is_file()
    }
    if actual_snapshot_files != expected_snapshot_files:
        raise ValueError("Pinned SigLIP2 snapshot contains missing or unexpected files")
    for name, digest in by_path.items():
        if name.startswith(prefix):
            verify_file(snapshot / name.removeprefix(prefix), digest)
    # The verified cache is the only source allowed for the upstream adaptor.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
