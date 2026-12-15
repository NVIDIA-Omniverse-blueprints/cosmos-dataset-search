# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Launch a Hugging Face checkpoint with upstream vLLM; no vendor runtime."""

import json
import os
import re
import runpy
import sys
from pathlib import Path


def command(env):
    model = env.get("MODEL_REPOSITORY", "").strip()
    revision = env.get("MODEL_REVISION", "").strip()
    served = env.get("SERVED_MODEL_NAME", "").strip()
    role = env.get("MODEL_ROLE", "")
    if not model or not served or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(
            "Set MODEL_REPOSITORY, SERVED_MODEL_NAME and a 40-character MODEL_REVISION"
        )
    if role not in {"evidence", "text"}:
        raise ValueError("MODEL_ROLE must be evidence or text")
    nemotron_omni = model == "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16"
    if nemotron_omni and role != "evidence":
        raise ValueError("The Nemotron Omni preset supports the evidence role only")
    numeric = {}
    for name, default in [
        ("TENSOR_PARALLEL_SIZE", "1"),
        ("MAX_MODEL_LEN", "131072"),
        ("MAX_OUTPUT_TOKENS", "65536"),
        ("MAX_NUM_SEQS", "1"),
    ]:
        numeric[name] = int(env.get(name, default))
        if numeric[name] < 1:
            raise ValueError(name + " must be positive")
    if numeric["MAX_MODEL_LEN"] <= numeric["MAX_OUTPUT_TOKENS"]:
        raise ValueError(
            "MAX_MODEL_LEN must exceed MAX_OUTPUT_TOKENS to leave prompt/media headroom"
        )
    args = [
        "vllm",
        "serve",
        model,
        "--revision",
        revision,
        "--served-model-name",
        served,
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--tensor-parallel-size",
        str(numeric["TENSOR_PARALLEL_SIZE"]),
        "--max-model-len",
        str(numeric["MAX_MODEL_LEN"]),
        "--max-num-seqs",
        str(numeric["MAX_NUM_SEQS"]),
        "--gpu-memory-utilization",
        "0.85" if nemotron_omni else "0.88" if role == "evidence" else "0.90",
    ]
    if nemotron_omni:
        # Use the shared adaptive sampling policy on the pinned 0.20.0 runtime;
        # Cosmos/Qwen flags and the Qwen budget API do not apply here.
        args += [
            "--dtype",
            "bfloat16",
            "--trust-remote-code",
            "--code-revision",
            revision,
            "--video-pruning-rate",
            "0",
            "--media-io-kwargs",
            json.dumps({"video": {"fps": 4, "num_frames": 40}}),
            "--limit-mm-per-prompt",
            json.dumps({"video": 1, "image": 40, "audio": 0}),
        ]
    elif role == "evidence":
        args += [
            "--dtype",
            "bfloat16",
            "--mm-encoder-tp-mode",
            "data",
            "--media-io-kwargs",
            json.dumps({"video": {"fps": 4, "num_frames": 40}}),
            "--limit-mm-per-prompt",
            json.dumps({"video": 1, "image": 40}),
            "--trust-request-mm-kwargs",
            "--async-scheduling",
            "--max-num-batched-tokens",
            "8192",
        ]
    else:
        # Keep Qwen precision and batch capacity aligned with the shared OSS chart.
        args += ["--dtype", "bfloat16", "--max-num-batched-tokens", "8192"]
    mode = env.get("MODEL_REASONING_MODE", "auto")
    if mode not in {"auto", "qwen", "native", "off"}:
        raise ValueError("Invalid MODEL_REASONING_MODE")
    if nemotron_omni:
        if mode == "qwen" or (mode == "auto" and "nemotron" not in served.lower()):
            raise ValueError(
                "Nemotron Omni requires a Nemotron served name or explicit native/off mode"
            )
        if mode != "off":
            args += ["--reasoning-parser", "nemotron_v3"]
        return args
    qwen_visual = role == "evidence" and (
        mode == "qwen" or (mode == "auto" and "qwen" in served.lower())
    )
    if (
        role == "evidence"
        and mode == "auto"
        and not qwen_visual
        and not any(
            family in served.lower().rsplit("/", 1)[-1]
            for family in ("cosmos3", "nemotron")
        )
    ):
        raise ValueError(
            "Unknown visual reasoning capability; set MODEL_REASONING_MODE=qwen, "
            "native or off explicitly (ADAPTIVE_VISUAL_REASONING_MODE in Compose/Helm)"
        )
    if (
        qwen_visual
        and mode == "auto"
        and not (
            re.match(r"qwen3\.(5|8)(?:-|$)", served.lower().rsplit("/", 1)[-1])
            and "instruct" not in served.lower()
        )
    ):
        raise ValueError(
            "Set MODEL_REASONING_MODE=qwen or off for this Qwen visual model"
        )
    text_reasoning = role == "text"
    if text_reasoning:
        modes = [
            env.get(f"ADAPTIVE_{role}_REASONING_MODE", "auto")
            for role in ("PLANNER", "RERANKER", "JUDGE")
        ]
        if any(mode not in {"auto", "qwen", "off"} for mode in modes):
            raise ValueError("Invalid adaptive text reasoning mode")
        # All three roles share this server. Keep parsing/budget enforcement if
        # any role still needs reasoning; only an explicit all-off skips it.
        text_reasoning = any(mode != "off" for mode in modes)
    if text_reasoning or qwen_visual:
        # Qwen3.5/3.8 text and visual budgets must be enforced by vLLM, not silently ignored.
        args += [
            "--reasoning-parser",
            "qwen3",
            "--reasoning-config",
            json.dumps(
                {"reasoning_start_str": "<think>", "reasoning_end_str": "</think>"}
            ),
        ]
    elif role == "evidence" and mode != "off" and "cosmos3" in model.lower():
        # Native Cosmos returns its tags in content. The budget processor needs
        # boundaries, independently of a response-extraction reasoning parser.
        args += [
            "--reasoning-config",
            json.dumps(
                {"reasoning_start_str": "<think>", "reasoning_end_str": "</think>"}
            ),
        ]
    return args


def main():
    """Load an optional external credential before starting the pinned model."""
    args = command(os.environ)
    if os.environ.get("HOME") == "/cache/home":
        Path("/cache/home").mkdir(parents=True, exist_ok=True)
    if "--reasoning-config" in args:
        runpy.run_path(str(Path(__file__).with_name("check-reasoning.py")))[
            "check_runtime"
        ]()
    token_file = os.environ.get("HF_TOKEN_FILE")
    if token_file:
        try:
            token = Path(token_file).read_text().strip()
        except (OSError, UnicodeError):
            raise SystemExit(
                "Unable to read the configured Hugging Face token file"
            ) from None
        if token:
            os.environ["HF_TOKEN"] = token
    os.execv(
        sys.executable, [sys.executable, "-m", "vllm.entrypoints.cli.main", *args[1:]]
    )


if __name__ == "__main__":
    main()
