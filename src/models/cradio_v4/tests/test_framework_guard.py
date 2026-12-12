# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reject replacement of the inherited inference framework during installation."""

import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/check_framework.py"
SPEC = importlib.util.spec_from_file_location("cradio_framework", SCRIPT)
FRAMEWORK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FRAMEWORK)


@pytest.fixture
def inherited():
    return {
        "packages": {
            **FRAMEWORK.EXPECTED,
            "nvidia-cuda-runtime-cu13": "0.0.0a0",
            "torchao": "0.16.0+gita89eaab2",
        },
        "cuda": "13.1",
        "cudnn": 91900,
    }


def test_same_framework_is_accepted(inherited):
    FRAMEWORK.validate(inherited)
    FRAMEWORK.validate(copy.deepcopy(inherited), inherited)


@pytest.mark.parametrize(
    "package,replacement",
    [
        ("torch", "2.11.0+cu130"),
        ("torchvision", "0.26.0+cu130"),
        ("nvidia-nvimgcodec-cu13", "0.7.0.11"),
        ("nvidia-nvjpeg", "13.0.2.28"),
        ("pytorch-triton", "3.6.0"),
        ("triton-kernels", "1.1.0"),
    ],
)
def test_wrong_base_or_decoder_fails_even_before_install(
    inherited, package, replacement
):
    inherited["packages"][package] = replacement
    with pytest.raises(ValueError, match=package):
        FRAMEWORK.validate(inherited)


@pytest.mark.parametrize("field,value", [("cuda", "13.0"), ("cudnn", 91800)])
def test_changed_loaded_cuda_or_cudnn_fails(inherited, field, value):
    inherited[field] = value
    with pytest.raises(ValueError, match="CUDA/cuDNN"):
        FRAMEWORK.validate(inherited)


@pytest.mark.parametrize("change", ["missing", "updated", "added"])
def test_transitive_framework_changes_fail(inherited, change):
    candidate = copy.deepcopy(inherited)
    if change == "missing":
        del candidate["packages"]["torchao"]
    elif change == "updated":
        candidate["packages"]["torchao"] = "0.17.0"
    else:
        # A separate public Triton distribution can shadow NVIDIA's module.
        candidate["packages"]["triton"] = "3.6.0"
    with pytest.raises(ValueError, match="changed the inherited framework"):
        FRAMEWORK.validate(candidate, inherited)


def test_missing_required_decoder_fails(inherited):
    del inherited["packages"]["nvidia-nvjpeg"]
    with pytest.raises(ValueError, match="nvidia-nvjpeg"):
        FRAMEWORK.validate(inherited)


def test_snapshot_uses_visible_overlay_versions_and_ignores_application_packages(
    monkeypatch,
):
    distributions = [
        SimpleNamespace(metadata={"Name": "Torch"}),
        SimpleNamespace(metadata={"Name": "torch"}),
        SimpleNamespace(metadata={"Name": "triton_kernels"}),
        SimpleNamespace(metadata={"Name": "fastapi"}),
        SimpleNamespace(metadata={"Name": "pillow"}),
    ]
    visible_versions = {"torch": "overlay", "triton-kernels": "vendor"}
    monkeypatch.setattr(FRAMEWORK.metadata, "distributions", lambda: distributions)
    monkeypatch.setattr(FRAMEWORK.metadata, "version", visible_versions.__getitem__)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            version=SimpleNamespace(cuda="13.1"),
            backends=SimpleNamespace(cudnn=SimpleNamespace(version=lambda: 91900)),
        ),
    )
    assert FRAMEWORK.snapshot() == {
        "packages": visible_versions,
        "cuda": "13.1",
        "cudnn": 91900,
    }


def test_cli_writes_inventory_and_exact_constraints(tmp_path, monkeypatch, inherited):
    baseline = tmp_path / "baseline.json"
    output = tmp_path / "candidate.json"
    constraints = tmp_path / "framework-constraints.txt"
    baseline.write_text(json.dumps(inherited))
    monkeypatch.setattr(FRAMEWORK, "snapshot", lambda: copy.deepcopy(inherited))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            "--baseline",
            str(baseline),
            "--output",
            str(output),
            "--constraints",
            str(constraints),
        ],
    )
    FRAMEWORK.main()
    assert json.loads(output.read_text()) == inherited
    assert dict(line.split("==") for line in constraints.read_text().splitlines()) == (
        inherited["packages"]
    )


def test_cli_does_not_write_success_inventory_after_drift(
    tmp_path, monkeypatch, inherited
):
    output = tmp_path / "candidate.json"
    inherited["packages"]["torch"] = "2.11.0+cu130"
    monkeypatch.setattr(FRAMEWORK, "snapshot", lambda: inherited)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--output", str(output)])
    with pytest.raises(ValueError, match="torch"):
        FRAMEWORK.main()
    assert not output.exists()
