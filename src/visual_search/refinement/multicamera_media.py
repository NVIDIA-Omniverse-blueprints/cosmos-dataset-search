# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded, ephemeral camera contact sheets for a single-video VLM interface.

Only declared shared clocks permit synchronized evidence. Independent clips
retain local timestamps and are explicitly labelled as unsynchronized. Full
frames are letterboxed, never cropped. Source bytes, decoded frames and the
composite are removed before returning the in-memory model reference.
"""

from __future__ import annotations

import base64
import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable, Mapping, Sequence

from PIL import Image, ImageDraw, ImageFont

from ..common.media_access import (
    MediaAccessError,
    MediaTooLargeError,
    ResolvedRefinementMedia,
    read_refinement_media_payload,
)
from ..common.multicamera import CameraRefinementContext
from .nim_client import NIMRequestCancelled

_TILE_WIDTH = 640
_TILE_HEIGHT = 384
_LABEL_HEIGHT = 40
_MAX_FRAMES = 40
_MAX_DURATION = 120.0


def _run(command: list[str], should_cancel: Callable[[], bool]) -> bytes:
    """Poll an exact child process so cancellation releases its resources."""
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    ) as process:
        try:
            for _ in range(240):
                if should_cancel():
                    raise NIMRequestCancelled()
                try:
                    output, _ = process.communicate(timeout=0.5)
                    if process.returncode:
                        raise ValueError("Media processing failed.")
                    return output
                except subprocess.TimeoutExpired:
                    continue
            raise ValueError("Media processing exceeded its time limit.")
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()


def resolve_camera_bundle_media(
    views: Sequence[Mapping[str, Any]],
    context: CameraRefinementContext,
    *,
    maximum_bytes: int,
    should_cancel: Callable[[], bool],
) -> ResolvedRefinementMedia:
    """Resolve all frozen views through the existing storage access policy.

    The aggregate source-byte limit is specific to camera bundles.
    Decoding is sequential and the output has at most forty sampled frames.
    No provider exception or temporary media path escapes this adapter.
    """
    try:
        if not 2 <= len(views) <= 64:
            raise ValueError("A camera bundle needs two to sixty-four views.")
        timeline = {
            item.camera_view: item.offset_seconds for item in context.view_timelines
        }
        aligned = context.time_alignment != "unknown" and all(
            timeline.get(view["retrieval"]["metadata"]["camera_view"]) is not None
            for view in views
        )
        offsets = [
            float(timeline[view["retrieval"]["metadata"]["camera_view"]])
            if aligned
            else 0.0
            for view in views
        ]
        origin = min(offsets)
        delays = [offset - origin for offset in offsets]
        with TemporaryDirectory(prefix="refinement-cameras-") as temporary:
            root = Path(temporary)
            consumed = 0
            durations = []
            for index, view in enumerate(views):
                if should_cancel():
                    raise NIMRequestCancelled()
                remaining = maximum_bytes - consumed
                if remaining <= 0:
                    raise MediaTooLargeError(maximum_bytes)
                payload = read_refinement_media_payload(
                    view["media"], maximum_bytes=remaining
                )
                consumed += len(payload)
                source = root / f"view-{index}.mp4"
                source.write_bytes(payload)
                del payload
                duration = float(
                    _run(
                        [
                            "ffprobe",
                            "-v",
                            "error",
                            "-show_entries",
                            "format=duration",
                            "-of",
                            "default=noprint_wrappers=1:nokey=1",
                            str(source),
                        ],
                        should_cancel,
                    )
                    .decode("ascii")
                    .strip()
                )
                if not math.isfinite(duration) or not 0 < duration <= _MAX_DURATION:
                    raise ValueError("Invalid camera duration.")
                durations.append(duration)

            duration = max(delay + length for delay, length in zip(delays, durations))
            if duration > _MAX_DURATION:
                raise ValueError("The shared camera interval is too long.")
            fps = min(2.0, _MAX_FRAMES / duration)
            frame_count = min(_MAX_FRAMES, math.ceil(duration * fps))
            for index, (delay, length) in enumerate(zip(delays, durations)):
                frames = root / f"frames-{index}"
                frames.mkdir()
                # Pad with black; repeating the final source frame would invent
                # evidence outside that camera's actual recorded interval.
                video_filter = (
                    f"setpts=PTS-STARTPTS,tpad=start_duration={delay}:start_mode=add:"
                    f"stop_duration={max(0.0, duration - delay - length) + 1 / fps}:stop_mode=add:color=black,"
                    f"fps={fps},scale={_TILE_WIDTH}:{_TILE_HEIGHT}:force_original_aspect_ratio=decrease,"
                    f"pad={_TILE_WIDTH}:{_TILE_HEIGHT}:(ow-iw)/2:(oh-ih)/2:color=black"
                )
                _run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        "-threads",
                        "1",
                        "-i",
                        str(root / f"view-{index}.mp4"),
                        "-vf",
                        video_filter,
                        "-frames:v",
                        str(frame_count),
                        "-threads",
                        "1",
                        str(frames / "%03d.jpg"),
                    ],
                    should_cancel,
                )

            columns = min(3, len(views))
            rows = math.ceil(len(views) / columns)
            # Many-camera customer schemas stay bounded by a 1920x1920 canvas.
            tile_width = min(_TILE_WIDTH, 1920 // columns)
            tile_height = (
                min(_TILE_HEIGHT, max(32, 1920 // rows - _LABEL_HEIGHT)) // 2 * 2
            )
            font = ImageFont.load_default(size=18)
            for frame in range(frame_count):
                if should_cancel():
                    raise NIMRequestCancelled()
                canvas = Image.new(
                    "RGB",
                    (columns * tile_width, rows * (tile_height + _LABEL_HEIGHT)),
                    "black",
                )
                draw = ImageDraw.Draw(canvas)
                position = frame / fps
                for index, view in enumerate(views):
                    x = index % columns * tile_width
                    y = index // columns * (tile_height + _LABEL_HEIGHT)
                    name = view["retrieval"]["metadata"]["camera_view"]
                    active = (
                        delays[index] <= position < delays[index] + durations[index]
                    )
                    label = f"{name} | {'T' if aligned else 'LOCAL'}={position + origin:.2f}s"
                    draw.text((x + 8, y + 8), label, fill="white", font=font)
                    if active:
                        source_frame = root / f"frames-{index}" / f"{frame + 1:03d}.jpg"
                        if not source_frame.exists():
                            raise ValueError("A decoded camera frame is missing.")
                        with Image.open(source_frame) as image:
                            image.thumbnail((tile_width, tile_height))
                            canvas.paste(
                                image,
                                (
                                    x + (tile_width - image.width) // 2,
                                    y
                                    + _LABEL_HEIGHT
                                    + (tile_height - image.height) // 2,
                                ),
                            )
                    else:
                        draw.text(
                            (x + 8, y + _LABEL_HEIGHT + 20),
                            "OUTSIDE VIEW INTERVAL",
                            fill="white",
                            font=font,
                        )
                canvas.save(root / f"sheet-{frame:03d}.jpg", quality=90)
                canvas.close()

            output = root / "camera-bundle.mp4"
            _run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-framerate",
                    str(fps),
                    "-i",
                    str(root / "sheet-%03d.jpg"),
                    "-c:v",
                    "libx264",
                    "-threads",
                    "1",
                    "-pix_fmt",
                    "yuv420p",
                    "-crf",
                    "18",
                    "-movflags",
                    "+faststart",
                    str(output),
                ],
                should_cancel,
            )
            if output.stat().st_size > maximum_bytes:
                raise MediaTooLargeError(maximum_bytes)
            encoded = base64.b64encode(output.read_bytes()).decode("ascii")
        return ResolvedRefinementMedia(
            reference=f"data:video/mp4;base64,{encoded}",
            duration_seconds=frame_count / fps,
        )
    except (MediaAccessError, NIMRequestCancelled):
        raise
    except Exception:
        raise MediaAccessError(
            "REFINEMENT_CAMERA_BUNDLE_UNAVAILABLE",
            "The parent clip's camera views could not be rendered for refinement.",
        ) from None
