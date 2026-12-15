# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Execute the real C-Radio Helm selection block without cluster access."""

import os
import subprocess
from pathlib import Path

import pytest

BRINGUP = Path(__file__).resolve().parents[3] / "infra/blueprint/bringup"


@pytest.mark.parametrize(
    "image,override,expected",
    [
        ("example.com/cradio-v4:release", None, "cds-registry"),
        ("example.com/cradio-v4:release", "operator-secret", "operator-secret"),
        ("example.com/cradio-v4:release", "", ""),
    ],
)
def test_pull_secret_selection_preserves_explicit_operator_choice(
    image, override, expected
):
    source = (BRINGUP / "k8s_up.sh").read_text()
    block = source[
        source.index("CRADIO_HELM_ARGS=()") : source.index(
            "\nCAPTION_EMBED_PROVIDER=", source.index("CRADIO_HELM_ARGS=()")
        )
    ]
    functions = """helm() { printf 'helm'; printf ' <%s>' "$@"; printf '\\n'; }"""
    env = {"PATH": os.environ["PATH"], "CRADIO_V4_NIM_IMAGE": image}
    if override is not None:
        env["CRADIO_V4_IMAGE_PULL_SECRET"] = override
    result = subprocess.run(
        ["bash", "-c", "set -euo pipefail\n" + functions + "\n" + block],
        cwd=BRINGUP,
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert f"<imagePullSecret={expected}>" in result.stdout
    assert f"<image={image}>" in result.stdout
    assert "helm <upgrade> <--install> <cradio-v4-nim>" in result.stdout
