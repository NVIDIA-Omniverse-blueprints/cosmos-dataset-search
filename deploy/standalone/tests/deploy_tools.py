# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tool requirements for optional local tests and strict release validation."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest


def deployment_tool(name):
    """Fail release checks, or explicitly skip local checks, if a tool is absent."""
    variable = name.upper() + "_BIN"
    executable = shutil.which(os.getenv(variable) or name)
    if executable:
        return executable
    message = f"{name} executable not found; install it or set {variable}"
    if os.getenv("REQUIRE_DEPLOY_TOOLS") == "1":
        pytest.fail(message + " (REQUIRE_DEPLOY_TOOLS=1)", pytrace=False)
    pytest.skip(message)


# Customer-built images are required inputs to the source release.
RENDER_IMAGES = {
    "CDS_IMAGE": "example/cds:test",
    "ADAPTIVE_IMAGE": "example/cds:test",
    "COSMOS_EMBED_IMAGE": "example/ce1:test",
    "CRADIO_V4_NIM_IMAGE": "example/cradio-v4:test",
    "METADATA_POSTGRES_IMAGE": "example/postgres:test",
}


def render_environment():
    return {**RENDER_IMAGES, "PATH": os.environ["PATH"], "HOME": os.environ["HOME"]}


def copy_deployment_files(root, output):
    """Copy tracked deployment inputs, docs and CLIs outside the app source tree."""
    paths = subprocess.check_output(
        [
            "git", "ls-files", "-z", "--", "deploy/standalone", "infra/blueprint",
            "docs", "scripts/evals/adaptive_retrieval", "README.md",
        ],
        cwd=root,
    )
    for entry in paths.split(b"\0"):
        if entry:
            path = Path(os.fsdecode(entry))
            destination = output / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / path, destination)
    return output
