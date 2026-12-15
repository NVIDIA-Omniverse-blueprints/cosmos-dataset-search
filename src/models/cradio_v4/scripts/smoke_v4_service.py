#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the actual v4 service identity, vectors, text/image and pyramid paths."""

import argparse
import base64
import json
import math
import struct
import urllib.error
import urllib.request
import zlib
from pathlib import Path

MODEL = "nvidia/c-radio-v4-h"
REVISION = "0057b339059c0b9e1b4ba996f975410ebbfdfcc8"
TEXT_REVISION = "a713301b217d38485fb2204c808367d10bc3cc40"
PROFILES = {
    "c-radio_v4-h": (MODEL, REVISION, 1536),
    "c-radio_v4-h-av": (
        "nvidia/c-radio-v4-h-av",
        "2d825817ef75b12d7f20e44fa21b555cca94d63c",
        512,
    ),
}


def fixture_png():
    def chunk(kind, payload):
        crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
        return struct.pack("!I", len(payload)) + kind + payload + struct.pack("!I", crc)

    rows = b"".join(b"\0" + bytes((row % 256, 50, 200)) * 512 for row in range(512))
    image = b"\x89PNG\r\n\x1a\n"
    image += chunk(b"IHDR", struct.pack("!IIBBBBB", 512, 512, 8, 2, 0, 0, 0))
    image += chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(image).decode()


def request(base_url, path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        base_url.rstrip("/") + path,
        data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as exc:
        return exc.code, json.load(exc)


def validate_response(response, count, profile="c-radio_v4-h"):
    model, revision, dimension = PROFILES[profile]
    assert response["model"] == model
    assert response["adaptor"] == "siglip2-g"
    assert response["model_revision"] == revision
    assert response["text_model_revision"] == TEXT_REVISION
    assert response["embedding_dim"] == dimension
    assert len(response["data"]) == count
    norms = []
    for index, item in enumerate(response["data"]):
        assert item["index"] == index
        vector = item["embedding"]
        assert len(vector) == dimension and all(math.isfinite(x) for x in vector)
        norm = math.sqrt(sum(x * x for x in vector))
        assert abs(norm - 1.0) < 1e-4, norm
        norms.append(norm)
    return {"count": count, "dimension": dimension, "norms": norms}


def smoke(base_url, profile="c-radio_v4-h"):
    model, revision, dimension = PROFILES[profile]
    status, metadata = request(base_url, "/v1/metadata")
    assert status == 200 and metadata["model"] == model
    assert metadata["model_revision"] == revision and metadata["normalized"]
    assert metadata["embedding_dim"] == dimension
    status, _ = request(base_url, "/v1/health/ready")
    assert status == 200
    image = fixture_png()
    cases = {
        "text_query": ({"input": "A red car.", "request_type": "query"}, 1),
        "bulk_text": ({"input": ["a car", "a boat"], "request_type": "bulk_text"}, 2),
        "image_query": ({"input": image, "request_type": "query"}, 1),
        "bulk_image": ({"input": [image, image], "request_type": "bulk_image"}, 2),
        "image_pyramid": (
            {"input": image, "request_type": "query", "pyramid": [[1, 1], [2, 2]]},
            5,
        ),
    }
    result = {"profile": profile, "metadata": metadata, "cases": {}}
    for name, (payload, count) in cases.items():
        status, response = request(
            base_url,
            "/v1/embeddings",
            {"model": model, "adaptor": "siglip2-g", **payload},
        )
        assert status == 200, (name, status, response)
        result["cases"][name] = validate_response(response, count, profile)
        if name == "image_pyramid":
            assert all(item["patch_metadata"] for item in response["data"])
    for name, (payload, expected_status) in {
        "wrong_model": ({"model": "nvidia/c-radio-v3-h"}, 400),
        "wrong_adaptor": ({"model": model, "adaptor": "clip"}, 422),
    }.items():
        status, response = request(
            base_url, "/v1/embeddings", {"input": "car", **payload}
        )
        assert status == expected_status, (name, status, response)
        result["cases"][name] = {"status": status}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8004")
    parser.add_argument("--profile", choices=PROFILES, default="c-radio_v4-h")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = smoke(args.url, args.profile)
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered)
    print(rendered)


if __name__ == "__main__":
    main()
