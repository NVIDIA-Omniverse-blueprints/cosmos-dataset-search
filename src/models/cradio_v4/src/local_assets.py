# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Portable receipts for explicitly staged, local-only fine-tuned model assets."""

import hashlib
import json
import re
from pathlib import Path

LOCAL_PROFILE_VERSION = "c-radio_v4-h-cds-av-ft-local"
LOCAL_MODEL_ID = "nvidia/c-radio-v4-h-cds-av-ft-local"
CHECKPOINT_FILENAME = "c-radio_v4-h_half-cds-av-ft.pth.tar"
PCA_FILENAME = "eigenvectors.npy"
RECIPE = "cds-av-ft-pca512-min384-v1"
MANIFEST_FILENAME = "local-model.json"

# This versioned recipe means: FP32 E.T projection of image and text head weights
# and biases, first 512 output dimensions, then L2 normalization. Images/patches
# use the existing bilinear resize and max_pixels cap, followed by an aspect-
# preserving short-edge minimum of 384 with dimensions aligned down to 16.
# The minimum takes precedence when satisfying it exceeds max_pixels.


def _validate_record(record: dict, filename: str) -> None:
    """Require canonical leaf filenames, positive sizes and SHA256 digests."""
    if not isinstance(record, dict) or record.get("path") != filename:
        raise ValueError(f"Local asset must use canonical relative path: {filename}")
    size = record.get("size")
    if type(size) is not int or size <= 0:
        raise ValueError(f"Local asset size must be a positive integer: {filename}")
    digest = record.get("sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError(f"Local asset SHA256 is invalid: {filename}")


def local_model_revision(checkpoint: dict, pca: dict) -> str:
    """Bind model identity to both local asset hashes and the processing recipe."""
    _validate_record(checkpoint, CHECKPOINT_FILENAME)
    _validate_record(pca, PCA_FILENAME)
    payload = {
        "checkpoint_sha256": checkpoint["sha256"],
        "pca_sha256": pca["sha256"],
        "recipe": RECIPE,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return "local-sha256:" + hashlib.sha256(canonical).hexdigest()


def build_local_manifest(checkpoint: dict, pca: dict | None = None) -> dict:
    """Create a portable receipt; checkpoint-only preparation remains incomplete."""
    _validate_record(checkpoint, CHECKPOINT_FILENAME)
    if pca is not None:
        _validate_record(pca, PCA_FILENAME)
    return {
        "schema_version": 1,
        "profile": LOCAL_PROFILE_VERSION,
        "checkpoint": dict(checkpoint),
        "pca": dict(pca) if pca is not None else None,
        "recipe": RECIPE,
        "model_revision": local_model_revision(checkpoint, pca) if pca else None,
    }


def validate_local_manifest(manifest: dict, require_complete: bool = True) -> dict:
    """Validate receipt metadata independently of the files' current location."""
    if not isinstance(manifest, dict):
        raise ValueError("Local model manifest must be a JSON object")
    if (
        type(manifest.get("schema_version")) is not int
        or manifest["schema_version"] != 1
    ):
        raise ValueError("Unsupported local model manifest schema")
    if manifest.get("profile") != LOCAL_PROFILE_VERSION:
        raise ValueError(
            "Local model manifest profile does not match the fine-tuned profile"
        )
    if manifest.get("recipe") != RECIPE:
        raise ValueError("Unsupported local model preprocessing recipe")
    _validate_record(manifest.get("checkpoint"), CHECKPOINT_FILENAME)
    pca = manifest.get("pca")
    if pca is None:
        if require_complete:
            raise ValueError(
                "Local fine-tuned profile requires eigenvectors.npy; preparation is incomplete"
            )
        if manifest.get("model_revision") is not None:
            raise ValueError("Incomplete local assets cannot declare a model revision")
    else:
        expected = local_model_revision(manifest["checkpoint"], pca)
        if manifest.get("model_revision") != expected:
            raise ValueError(
                "Local model revision does not match asset hashes and recipe"
            )
    return manifest


def load_local_manifest(directory: str | Path, require_complete: bool = True) -> dict:
    """Read a receipt and verify its canonical files without executing model data."""
    root = Path(directory).resolve()
    manifest_path = root / MANIFEST_FILENAME
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError(f"Missing regular local model manifest: {manifest_path}")
    try:
        manifest = validate_local_manifest(
            json.loads(manifest_path.read_text()), require_complete=require_complete
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read local model manifest: {manifest_path}") from exc
    for name in ("checkpoint", "pca"):
        record = manifest.get(name)
        if record is None:
            continue
        path = root / record["path"]
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing regular local asset: {path}")
        if path.stat().st_size != record["size"]:
            raise ValueError(f"Local asset size mismatch: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != record["sha256"]:
            raise ValueError(f"Local asset SHA256 mismatch: {path}")
    return manifest
