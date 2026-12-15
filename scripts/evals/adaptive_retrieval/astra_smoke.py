# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One bounded Astra vision/schema request; no retrieval or generation.

Uses a supplied clip or a synthetic blue clip. This verifies provider access and
our evidence contract, not search quality. Credentials and response content are
never written to the receipt. Requires the application environment and ffmpeg.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

from src.visual_search.hybrid.provider_io import (
    astra_response_format,
    frame_content,
    validate_original_tuples,
)
from src.visual_search.refinement.nim_client import HostedNIMClient
from src.visual_search.refinement import query_conditioned_rubric as qcr


def run(
    video,
    query,
    *,
    api_key,
    base_url="https://api.openai.com/v1",
    model="gpt-6-astra",
    max_tokens=4096,
):
    payload = video.read_bytes()
    if not payload or len(payload) > 32 * 1024 * 1024:
        raise ValueError("Use a nonempty clip no larger than 32 MiB")
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(video),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    duration = float(json.loads(probe.stdout)["format"]["duration"])
    # A fixed single-atom rubric keeps this connectivity/schema test to one call.
    rubric = qcr.validate_rubric_plan(
        query,
        {
            "query_summary": query,
            "logic": "A1",
            "atoms": [
                {
                    "id": "A1",
                    "condition": query,
                    "evidence_to_check": "Visible content across the sampled clip frames",
                    "met_when": "The requested condition is visibly established",
                    "not_met_when": "Visible evidence contradicts the requested condition",
                    "unknown_when": "The sampled frames do not establish the condition",
                }
            ],
        },
    )
    request = qcr.build_evidence_request(rubric)
    content, frames = frame_content(
        payload,
        duration,
        request.user_prompt,
        {
            "video_max_frames": 2,
            "video_min_frames": 2,
            "video_fps": 1,
            "frame_max_width": 320,
            "media_max_bytes": 2 * 1024 * 1024,
            "image_detail": "low",
        },
    )
    started = time.monotonic()
    with HostedNIMClient(
        model=model,
        base_url=base_url,
        api_key=api_key,
        max_retries=0,
        timeout_seconds=120,
    ) as client:
        completion = client.image_content_completion(
            content,
            system_prompt=request.system_prompt,
            response_format=astra_response_format(request.response_format),
            extra_body={
                "reasoning_effort": "medium",
                "max_completion_tokens": max_tokens,
            },
        )
    if completion.finish_reason == "length":
        raise ValueError(
            "Response hit the token cap; inspect before a deliberate retry"
        )
    value = completion.json()
    validate_original_tuples(value, request.response_format["json_schema"]["schema"])
    evidence = qcr.validate_evidence_response(rubric, value)
    return {
        "passed": True,
        "model": completion.model or model,
        "provider": (
            "direct-openai"
            if base_url.rstrip("/") == "https://api.openai.com/v1"
            else "configured-gateway"
        ),
        "reasoning_effort": "medium",
        "max_completion_tokens": max_tokens,
        "provider_requests": 1,
        "automatic_retries": 0,
        "frames": len(frames),
        "observations": len(evidence.observations),
        "video_sha256": hashlib.sha256(payload).hexdigest(),
        "seconds": round(time.monotonic() - started, 3),
        "usage": asdict(completion.usage) if completion.usage else None,
        "scope": "vision and structured evidence contract; no search-quality claim",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--query", default="A blue screen is visible.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="https://api.openai.com/v1")
    parser.add_argument("--model", default="gpt-6-astra")
    parser.add_argument(
        "--api-key-env",
        default="OPENAI_API_KEY",
        help="Credential environment variable; its _FILE counterpart is also supported",
    )
    parser.add_argument(
        "--max-completion-tokens",
        type=int,
        default=4096,
        choices=range(512, 8193),
        metavar="512..8192",
    )
    args = parser.parse_args()
    key = os.getenv(args.api_key_env, "").strip()
    key_file = os.getenv(args.api_key_env + "_FILE")
    if not key and key_file:
        try:
            key = Path(key_file).read_text().strip()
        except (OSError, UnicodeError):
            parser.error("Cannot read the configured credential _FILE")
    if not key:
        parser.error(
            "Configure the selected credential environment variable or its private _FILE outside Git"
        )
    try:
        with tempfile.TemporaryDirectory(prefix="astra-smoke-") as tmp:
            video = args.video
            if video is None:
                video = Path(tmp) / "blue.mp4"
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        "color=c=blue:s=320x240:r=2:d=1",
                        "-pix_fmt",
                        "yuv420p",
                        str(video),
                    ],
                    check=True,
                    capture_output=True,
                    timeout=30,
                )
            receipt = run(
                video,
                args.query,
                api_key=key,
                base_url=args.base_url,
                model=args.model,
                max_tokens=args.max_completion_tokens,
            )
            receipt["synthetic_fixture"] = args.video is None
    except Exception as exc:
        # Provider bodies, media paths and credentials must not reach logs.
        receipt = {
            "passed": False,
            "error_type": type(exc).__name__,
            "automatic_retries": 0,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
