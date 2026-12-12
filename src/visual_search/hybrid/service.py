# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Concrete single-video adaptive workflow, shared by HTTP and local execution."""

import json
import os
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path
from threading import Event, Lock
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator
from starlette.concurrency import run_in_threadpool

from ..refinement.nim_client import NIMRequestCancelled
from .adaptive_retrieval import RetrievalBranches, _candidates, canonical_media
from .adaptive_search import Protocol
from .generation import LocalVideoGenerator
from .multi_embedding import MultiEmbeddingOptions
from .scoring import AdaptiveScorer

# One generator request at a time per worker process. Other jobs can score or
# retrieve concurrently. The model service still owns admission across clients.
_GENERATION_SLOT = Lock()


def generate_once(generator, query, report, cancel=None):
    """Wait for the generator without dispatching cancelled or expired work."""
    cancel = cancel if cancel is not None else Event()
    while not cancel.is_set():
        if _GENERATION_SLOT.acquire(timeout=0.1):
            try:
                if cancel.is_set():
                    raise NIMRequestCancelled()
                report("generating_video")
                return generator.generate(query)
            finally:
                _GENERATION_SLOT.release()
    raise NIMRequestCancelled()


class InsufficientCandidates(ValueError):
    """A branch cannot satisfy the requested protocol; never silently shrink it."""

    def __init__(self, branch, requested, available):
        self.details = {
            "code": "INSUFFICIENT_CANDIDATES",
            "branch": branch,
            "requested": requested,
            "available": available,
        }
        super().__init__(
            f"{branch} retrieval has {available} unique candidates; {requested} required"
        )


def service_candidates(candidates, depth, branch):
    """Deduplicate ordered search IDs and reject undersized branches explicitly."""
    ids = tuple(dict.fromkeys(c["document_id"] for c in candidates))
    if len(ids) < depth:
        raise InsufficientCandidates(branch, depth, len(ids))
    return _candidates(ids[:depth], depth)


SMOKE_PROTOCOL = Protocol(
    depth=10,
    pool_size=10,
    judge_per_iteration=10,
    judge_final=10,
    max_unique_reranked=20,
    max_unique_judged=20,
)


GENERATION_PARAMETERS = {
    "seed": 20260926,
    "steps": 35,
    "resolution": "480",
    "num_output_frames": 121,
    "fps": 24.0,
    "guidance_scale": 6.0,
}


def validate_generated_video(payload):
    """Require a decodable single-stream video with 121 frames and positive duration."""
    with tempfile.TemporaryDirectory(prefix="adaptive-generation-") as directory:
        path = Path(directory) / "generated.mp4"
        path.write_bytes(payload)
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=nb_frames,duration",
                "-of",
                "json",
                str(path),
            ],
            check=True,
            capture_output=True,
            timeout=30,
        )
        streams = json.loads(probe.stdout)["streams"]
        if (
            len(streams) != 1
            or int(streams[0]["nb_frames"]) != 121
            or float(streams[0]["duration"]) <= 0
        ):
            raise ValueError("Unexpected generated video frame count or duration")
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-f", "null", "-"],
            check=True,
            capture_output=True,
            timeout=90,
        )


def default_protocol():
    """Resolve operator defaults at submission and persist them in the job request."""
    try:
        return Protocol(
            judge_per_iteration=int(os.getenv("ADAPTIVE_JUDGE_PER_ITERATION", "100")),
            judge_final=int(os.getenv("ADAPTIVE_JUDGE_FINAL", "200")),
        )
    except ValueError as error:
        raise ValueError(
            "Invalid adaptive judge defaults: ADAPTIVE_JUDGE_PER_ITERATION and "
            "ADAPTIVE_JUDGE_FINAL must be integers with "
            "1 <= per_iteration <= final <= 200"
        ) from error


class AdaptiveSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=8192)
    protocol: Protocol = Field(default_factory=default_protocol)
    multi_embedding: MultiEmbeddingOptions | None = None
    scoring_profile: Literal["report", "production"] = "production"

    @field_validator("scoring_profile")
    @classmethod
    def enabled_profile(cls, value):
        if (
            value == "report"
            and os.getenv("ADAPTIVE_ALLOW_REPORT_PROFILE", "false").lower() != "true"
        ):
            raise ValueError("Report profile requires operator opt-in")
        return value

    @field_validator("query")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("Query must not be blank")
        return value

    @field_validator("protocol")
    @classmethod
    def bounded(cls, value, info: ValidationInfo):
        if (
            value.depth > 400
            or value.max_trials > 17
            or value.max_unique_reranked > 800
            or value.max_unique_judged > 800
        ):
            raise ValueError("Adaptive request exceeds service scoring budgets")
        if (
            not (info.context or {}).get("stored_job")
            and value not in (default_protocol(), SMOKE_PROTOCOL)
            and os.getenv("ADAPTIVE_ALLOW_PROTOCOL_OVERRIDE", "false").lower() != "true"
        ):
            raise ValueError(
                "Custom protocol requires operator opt-in; default and 10/10/10 smoke protocols are always allowed"
            )
        return value

    @field_validator("protocol", mode="before")
    @classmethod
    def validate_protocol_types(cls, value):
        if isinstance(value, dict):
            if "final_size" in value:
                raise ValueError(
                    "final_size is no longer supported; specify judge_per_iteration "
                    "and judge_final explicitly"
                )
            try:
                return Protocol(**value)
            except TypeError:
                raise ValueError("Unknown protocol setting") from None
        return value


async def execute_adaptive(
    request,
    retrieve,
    *,
    report=lambda stage, **counts: None,
    cancel=None,
    attempt_observer=None,
):
    """Execute real generation and scoring; retrieve is the existing service search.

    retrieve receives a text/video query and top_k, and returns the existing
    FastSearchExecution. Only IDs and canonical media descriptors reach models.
    No metadata, captions or ground-truth labels are passed into scoring.
    """
    # Validate all model configuration before retrieval or billable generation.
    cancel = cancel if cancel is not None else Event()
    original_report = report

    def checked_report(stage, **counts):
        if cancel.is_set():
            raise NIMRequestCancelled()
        original_report(stage, **counts)

    report = checked_report
    report("validating")
    with AdaptiveScorer.from_env(request.scoring_profile, cancel=cancel) as scorer:
        for role in ("planner", "visual", "reranker", "judge"):
            getattr(scorer, role).attempt_observer = attempt_observer
        generator = LocalVideoGenerator()
        depth = request.protocol.depth
        report("retrieving_text")
        text = await retrieve({"text": request.query}, depth)
        text_ids = service_candidates(text.candidates, depth, "text")
        report("waiting_for_generator", text_candidates=len(text_ids))
        video, generation = await run_in_threadpool(
            generate_once, generator, request.query, report, cancel
        )
        report("retrieving_video", generated_videos=1)
        visual = await retrieve({"video": video}, depth)
        video_ids = service_candidates(visual.candidates, depth, "video")
        video = None
        media = {}
        for candidate in [*text.candidates, *visual.candidates]:
            clip = candidate["document_id"]
            descriptor = canonical_media(candidate["media"])
            if clip in media and media[clip] != descriptor:
                raise ValueError("Conflicting candidate media identity")
            media[clip] = descriptor
        branches = RetrievalBranches(
            request.query, text_ids, video_ids, request.protocol
        )
        report("building_rubric", video_candidates=len(video_ids))
        result = await run_in_threadpool(scorer.rank, branches, media, report=report)
        report("finalizing")
    # Return IDs/traces instead of reflecting arbitrary dataset metadata into outputs.
    return {
        **result,
        "protocol": asdict(request.protocol),
        "scoring_profile": request.scoring_profile,
        "generation": generation,
        "multi_embedding": (
            request.multi_embedding.model_dump() if request.multi_embedding else None
        ),
        "retrieval_receipts": {
            "text": getattr(text, "receipt", None),
            "video": getattr(visual, "receipt", None),
        },
    }
