# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep direct serving dependencies above the reviewed nSpect source findings."""

from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

REQUIREMENTS = Path(__file__).resolve().parents[1] / "requirements-oss.txt"
# December 1 source scan guidance, mapped to PyPI distribution names.
FLOORS = {
    "aiohttp": "3.14.5",
    "anyio": "4.16.0",
    "certifi": "2025.11.12",
    "click": "8.5.1",
    "datasets": "4.8.5",
    "filelock": "4.3.1",
    "fsspec": "2025.12.0",
    "idna": "3.20",
    "msgpack": "1.2.4",
    "pillow": "13.0.0",
    "pydantic": "2.14.4",
    "setuptools": "84.2.1",
    "soupsieve": "4.0",  # CVE-2026-126190 and CVE-2026-126191
    "transformers": "5.24.1",
    "urllib3": "2.8.0",
}


@pytest.mark.parametrize("name,minimum", FLOORS.items())
def test_serving_pin_meets_source_scan_guidance(name, minimum):
    requirements = {
        canonicalize_name(requirement.name): requirement
        for line in REQUIREMENTS.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
        for requirement in [Requirement(line)]
    }
    requirement = requirements[name]
    pins = list(requirement.specifier)
    assert len(pins) == 1 and pins[0].operator == "=="
    assert Version(pins[0].version) >= Version(minimum)
