# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Protect the public NVIDIA framework while installing service dependencies."""

import argparse
import importlib.metadata as metadata
import json
import re
from pathlib import Path

# Measured in the pinned public 26.02 amd64 image, matching the EA baseline.
EXPECTED = {
    "torch": "2.11.0a0+eb65b36914.nv26.2",
    "torchvision": "0.25.0a0+1e53952f.nv26.2.44259020",
    "pytorch-triton": "3.6.0+git9844da95.nv26.2",
    "triton-kernels": "1.0.0+git9844da95.nv26.2",
    "nvidia-nvimgcodec-cu13": "0.7.0.49",
    "nvidia-nvjpeg": "13.0.3.75",
    "cuda-bindings": "13.1.1",
    "cuda-pathfinder": "1.3.4",
    "cuda-python": "13.1.1",
}


def normalize(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def protected(name):
    name = normalize(name)
    return name.startswith(("torch", "triton", "nvidia-", "cuda-")) or name in {
        "apex",
        "flash-attn",
        "nvfuser",
        "pytorch-triton",
        "transformer-engine",
    }


def snapshot():
    import torch

    names = {
        normalize(distribution.metadata["Name"])
        for distribution in metadata.distributions()
        if distribution.metadata["Name"] and protected(distribution.metadata["Name"])
    }
    # version() resolves the visible distribution, including a venv overlay.
    return {
        "packages": {name: metadata.version(name) for name in sorted(names)},
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
    }


def validate(current, baseline=None):
    for name, version in EXPECTED.items():
        if current["packages"].get(name) != version:
            raise ValueError(f"Inherited framework package changed: {name}")
    if current["cuda"] != "13.1" or current["cudnn"] != 91900:
        raise ValueError("Inherited CUDA/cuDNN runtime changed")
    if baseline is not None and current != baseline:
        raise ValueError("Service dependencies changed the inherited framework")


def constraints(current):
    return "".join(
        f"{name}=={version}\n" for name, version in current["packages"].items()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--constraints", type=Path)
    args = parser.parse_args()
    current = snapshot()
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None
    validate(current, baseline)
    args.output.write_text(json.dumps(current, indent=2) + "\n")
    if args.constraints:
        args.constraints.write_text(constraints(current))


if __name__ == "__main__":
    main()
