# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve an immutable snapshot before vLLM-Omni loads model components.

Passing only --revision with a Hub model ID is insufficient in the pinned image:
some diffusion component loaders otherwise resolve the repository's default branch.
"""

import argparse
import os
from pathlib import Path
import re
import sys


def launch_args(argv, download):
    """Resolve a pinned snapshot and build the vLLM command from its local path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--revision", required=True)
    args, remaining = parser.parse_known_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("Use an immutable 40-character Hugging Face commit revision")
    snapshot = Path(download(repo_id=args.model, revision=args.revision)).resolve()
    if snapshot.name != args.revision or not snapshot.is_dir():
        raise ValueError("Resolved snapshot does not match the pinned revision")
    return ["vllm", "serve", str(snapshot), "--revision", args.revision, *remaining]


if __name__ == "__main__":
    from huggingface_hub import snapshot_download

    command = launch_args(sys.argv[1:], snapshot_download)
    os.execvp(command[0], command)
