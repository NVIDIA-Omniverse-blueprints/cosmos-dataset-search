# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Provider-compatible JSON schemas and bounded video frame sampling.

Adapt closed tuple schemas for Astra, validate responses against the original
schema, and sample timestamped JPEG frames for vision model requests.
"""
import base64
import hashlib
import math
from pathlib import Path
import subprocess
import tempfile


def astra_response_format(schema):
    """Adapt tuple arrays to the provider subset without changing result shape."""

    def adapt(node):
        if isinstance(node, list):
            return [adapt(item) for item in node]
        if not isinstance(node, dict):
            return node
        result = {key: adapt(value) for key, value in node.items()}
        if "prefixItems" in result:
            if result.get("items") is not False:
                raise ValueError("Only closed tuple schemas are supported")
            result["items"] = {"anyOf": result.pop("prefixItems")}
        return result

    return adapt(schema)


def validate_original_tuples(value, schema):
    """Retain tuple length, atom identity and ordering after wire adaptation."""
    kind = schema.get("type")
    types = {
        "object": dict,
        "array": list,
        "string": str,
        "integer": int,
        "number": (int, float),
        "boolean": bool,
    }
    if kind in types and (
        not isinstance(value, types[kind])
        or (kind in ("integer", "number") and isinstance(value, bool))
    ):
        raise ValueError("Response field type mismatch")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError("Response enum mismatch")
    if isinstance(value, str) and not schema.get("minLength", 0) <= len(
        value
    ) <= schema.get("maxLength", float("inf")):
        raise ValueError("Response string length mismatch")
    if isinstance(value, list) and not schema.get("minItems", 0) <= len(
        value
    ) <= schema.get("maxItems", float("inf")):
        raise ValueError("Response array length mismatch")
    if kind in ("integer", "number") and (
        not math.isfinite(value)
        or not schema.get("minimum", -float("inf"))
        <= value
        <= schema.get("maximum", float("inf"))
    ):
        raise ValueError("Response numeric range mismatch")
    if (
        kind == "object"
        and schema.get("additionalProperties") is False
        and set(value) - set(schema.get("properties", {}))
    ):
        raise ValueError("Response contains undeclared fields")
    if "const" in schema and value != schema["const"]:
        raise ValueError("Original tuple atom identity/order mismatch")
    if "prefixItems" in schema:
        items = schema["prefixItems"]
        if not isinstance(value, list) or len(value) != len(items):
            raise ValueError("Original tuple coverage mismatch")
        for item, item_schema in zip(value, items):
            validate_original_tuples(item, item_schema)
    elif isinstance(schema.get("items"), dict) and isinstance(value, list):
        for item in value:
            validate_original_tuples(item, schema["items"])
    if schema.get("type") == "object":
        if (
            not isinstance(value, dict)
            or not set(schema.get("required", [])) <= value.keys()
        ):
            raise ValueError("Original tuple object fields missing")
        for key, item_schema in schema.get("properties", {}).items():
            if key in value:
                validate_original_tuples(value[key], item_schema)


def frame_content(payload, duration, user, config):
    """Bounded full-clip frame transport shared by both vision variants."""
    count = min(
        config["video_max_frames"],
        max(config["video_min_frames"], math.ceil(duration * config["video_fps"])),
    )
    fps = count / duration
    with tempfile.TemporaryDirectory(prefix="adaptive-frames-") as directory:
        source = Path(directory) / "clip.mp4"
        source.write_bytes(payload)
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-threads",
                "1",
                "-i",
                str(source),
                "-vf",
                f"fps={fps:.12f},scale=min({config['frame_max_width']}\\,iw):-2",
                "-frames:v",
                str(count),
                "-q:v",
                "3",
                "-threads",
                "1",
                str(Path(directory) / "frame-%03d.jpg"),
            ],
            check=True,
            capture_output=True,
            timeout=90,
        )
        frames = [p.read_bytes() for p in sorted(Path(directory).glob("frame-*.jpg"))]
    if not config["video_min_frames"] <= len(frames) <= config["video_max_frames"]:
        raise ValueError("Decoded frame count outside protocol")
    if sum(map(len, frames)) > config["media_max_bytes"]:
        raise ValueError("Decoded frames exceed media envelope")
    content = [
        {
            "type": "text",
            "text": user
            + f"\nVideo duration: {duration:.3f}s. Ordered frames span the full clip; "
            "timestamps are approximate sampling times. Motion between frames may be unobserved.",
        }
    ]
    receipts = []
    for i, frame in enumerate(frames):
        timestamp = i / fps
        content.extend(
            [
                {
                    "type": "text",
                    "text": f"Frame {i + 1}; approximately {timestamp:.3f}s",
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/jpeg;base64,"
                        + base64.b64encode(frame).decode("ascii"),
                        "detail": config["image_detail"],
                    },
                },
            ]
        )
        receipts.append(
            {
                "time_seconds_approximate": timestamp,
                "sha256": hashlib.sha256(frame).hexdigest(),
            }
        )
    return content, receipts
