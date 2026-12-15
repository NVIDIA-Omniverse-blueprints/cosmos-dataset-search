# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check launcher flags against help from the pinned image, without loading models.

Requires Docker and the pinned images already pulled. No GPU, credentials, model
weights, network access or host mounts are passed to the check containers.
"""

import re
import runpy
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
CHART = ROOT / "infra/blueprint/bringup/adaptive-search"


def validate_flags(command, help_text):
    """Reject unsupported flags; substring matches must not hide removed options."""
    supported = set(re.findall(r"--[a-z][a-z0-9-]*", help_text))
    used = {arg.split("=", 1)[0] for arg in command if arg.startswith("--")}
    missing = used - supported
    if missing:
        raise ValueError(
            "Pinned vLLM CLI does not support: " + ", ".join(sorted(missing))
        )


def main():
    values = yaml.safe_load((CHART / "values.yaml").read_text())["models"]
    launch = runpy.run_path(str(CHART / "files/serve-model.py"))["command"]
    presets = [(role, values[role]) for role in ("evidence", "text")]
    for name, role in (
        ("super", "evidence"),
        ("nemotron", "evidence"),
        ("qwen38", "text"),
    ):
        override = yaml.safe_load((CHART / f"values-{name}.yaml").read_text())[
            "models"
        ][role]
        presets.append((role, {**values[role], **override}))
    presets += [("evidence", model) for role, model in presets if role == "text"]
    help_by_image = {}
    budget_checked = set()
    for role, model in presets:
        image = model["image"]
        if image not in help_by_image:
            result = subprocess.run(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--pull=never",
                    "--network=none",
                    "--entrypoint",
                    "python3",
                    image,
                    "-m",
                    "vllm.entrypoints.cli.main",
                    "serve",
                    "--help=all",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
            help_by_image[image] = result.stdout
        command = launch(
            {
                "MODEL_ROLE": role,
                "MODEL_REPOSITORY": model["repository"],
                "MODEL_REVISION": model["revision"],
                "SERVED_MODEL_NAME": model["model"],
                "TENSOR_PARALLEL_SIZE": str(model["tensorParallelSize"]),
                "MAX_MODEL_LEN": str(model["maxModelLen"]),
                "MAX_NUM_SEQS": str(model["maxNumSeqs"]),
            }
        )
        validate_flags(command, help_by_image[image])
        budget_required = "--reasoning-config" in command
        if budget_required and image not in budget_checked:
            subprocess.run(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--pull=never",
                    "--network=none",
                    "--entrypoint",
                    "python3",
                    image,
                    "-c",
                    (CHART / "files/check-reasoning.py").read_text(),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
            budget_checked.add(image)
        print(f"{role} {model['repository']}: launcher flags supported by {image}")


if __name__ == "__main__":
    main()
