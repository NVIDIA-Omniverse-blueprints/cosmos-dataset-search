# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "generator_start", Path(__file__).parents[1] / "scripts/start-adaptive-generator.py"
)
start = importlib.util.module_from_spec(spec)
spec.loader.exec_module(start)


def test_serves_resolved_snapshot_instead_of_mutable_repo_id(tmp_path):
    """Serve the pinned local snapshot rather than allowing a mutable Hub lookup."""
    revision = "a" * 40
    snapshot = tmp_path / "snapshots" / revision
    snapshot.mkdir(parents=True)
    calls = []

    def download(**kwargs):
        """Record the requested immutable model revision or reject an unexpected download."""
        calls.append(kwargs)
        return str(snapshot)

    command = start.launch_args(
        [
            "nvidia/Cosmos3-Super",
            "--revision",
            revision,
            "--omni",
            "--dtype",
            "bfloat16",
        ],
        download,
    )
    assert calls == [{"repo_id": "nvidia/Cosmos3-Super", "revision": revision}]
    assert command == [
        "vllm",
        "serve",
        str(snapshot),
        "--revision",
        revision,
        "--omni",
        "--dtype",
        "bfloat16",
    ]


def test_rejects_mutable_revision_before_download():
    """Reject mutable revision names before performing model downloads."""

    def download(**kwargs):
        """Record the requested immutable model revision or reject an unexpected download."""
        pytest.fail("Mutable revision must be rejected before download")

    with pytest.raises(SystemExit):
        start.launch_args(["nvidia/Cosmos3-Super", "--revision", "main"], download)


def test_rejects_wrong_resolved_snapshot(tmp_path):
    """Reject a download result that does not identify the requested revision."""
    with pytest.raises(ValueError):
        start.launch_args(
            ["nvidia/Cosmos3-Super", "--revision", "a" * 40], lambda **_: str(tmp_path)
        )
