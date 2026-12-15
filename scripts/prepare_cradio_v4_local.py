#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stage local C-RADIO finetuned assets without loading or publishing weights."""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path


def _receipt_module():
    path = (
        Path(__file__).resolve().parents[1] / "src/models/cradio_v4/src/local_assets.py"
    )
    spec = importlib.util.spec_from_file_location("cradio_local_assets", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _absolute_path(value):
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise argparse.ArgumentTypeError("Use an absolute local filesystem path")
    return path


def _record(path, filename):
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    if not size:
        raise ValueError(f"Asset is empty: {path}")
    return {"path": filename, "size": size, "sha256": digest.hexdigest()}


def _stage(source, destination):
    if not source.is_file():
        raise ValueError(f"Missing local asset: {source}")
    if destination.is_symlink():
        raise ValueError(f"Bundle asset must not be a symlink: {destination}")
    if destination.exists():
        existing = _record(destination, destination.name)
        if existing != _record(source, destination.name):
            raise ValueError(
                f"Refusing to replace different asset: {destination}; use a new bundle directory"
            )
        return existing
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, prefix=".asset-", delete=False
        ) as target:
            temporary = Path(target.name)
            with source.open("rb") as original:
                for chunk in iter(lambda: original.read(1024 * 1024), b""):
                    target.write(chunk)
        record = _record(temporary, destination.name)
        temporary.chmod(0o644)
        # A concurrent preparation must never replace an existing asset.
        os.link(temporary, destination)
        return record
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def prepare(checkpoint, eigenvectors, output_dir):
    receipt = _receipt_module()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / receipt.MANIFEST_FILENAME
    if manifest_path.is_symlink():
        raise ValueError(f"Bundle manifest must not be a symlink: {manifest_path}")
    checkpoint_record = _stage(checkpoint, output_dir / receipt.CHECKPOINT_FILENAME)
    pca_path = output_dir / receipt.PCA_FILENAME
    # Preserve a previously completed bundle when rerunning without --eigenvectors.
    if eigenvectors is None and pca_path.exists():
        eigenvectors = pca_path
    pca_record = _stage(eigenvectors, pca_path) if eigenvectors is not None else None
    manifest = receipt.build_local_manifest(checkpoint_record, pca_record)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output_dir, prefix=".manifest-", mode="w", delete=False
        ) as target:
            temporary = Path(target.name)
            json.dump(manifest, target, indent=2)
            target.write("\n")
        temporary.chmod(0o644)
        temporary.replace(manifest_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=_absolute_path, required=True)
    parser.add_argument("--eigenvectors", type=_absolute_path)
    parser.add_argument("--output-dir", type=_absolute_path, required=True)
    args = parser.parse_args(argv)
    try:
        manifest = prepare(args.checkpoint, args.eigenvectors, args.output_dir)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Local asset preparation failed: {exc}\n")
    print(f"Local bundle: {args.output_dir.resolve()}")
    if manifest["pca"] is None:
        print(
            "INCOMPLETE: checkpoint staged; eigenvectors.npy is still required. "
            "Rerun with --eigenvectors before starting the finetuned service."
        )
    else:
        print(f"Asset receipt: {manifest['model_revision']}")
        print(
            "Both files staged. Startup verifies hashes, PCA shape and model compatibility; "
            "this receipt is not a publisher signature or an inference validation."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
