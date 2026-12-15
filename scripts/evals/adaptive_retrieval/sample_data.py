# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate a small synthetic video fixture; optionally upload/index it in CDS.

Run with --output outside Git. Indexing requires an existing operator-owned S3
bucket and CDS endpoint. No downloaded dataset, private sample, or labels needed.
This tests installation and media plumbing, not retrieval quality.
"""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


def atomic_json(path, value):
    """Publish a complete state record; one bootstrapper owns the output directory."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def validate_clip(path):
    """Reject truncated or incompatible cached fixtures before hashing/uploading."""
    try:
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=width,height,nb_frames,duration",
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
            or (streams[0]["width"], streams[0]["height"], int(streams[0]["nb_frames"]))
            != (320, 240, 121)
            or float(streams[0]["duration"]) <= 0
        ):
            raise ValueError("Unexpected synthetic clip dimensions/duration")
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-f", "null", "-"],
            check=True,
            capture_output=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        raise ValueError(
            "Synthetic sample clip is invalid; remove that clip and rerun generation"
        ) from None


def generate(root):
    """Create reusable synthetic clips and a manifest outside the repository."""
    root.mkdir(parents=True, exist_ok=True)
    clips = []
    for index, color in enumerate(("red", "green", "blue", "yellow") * 3):
        path = root / f"clip-{index:02d}.mp4"
        if path.exists():
            validate_clip(path)
        else:
            with tempfile.NamedTemporaryFile(
                dir=root, suffix=".mp4", prefix=".clip-", delete=False
            ) as handle:
                temporary = Path(handle.name)
            try:
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-y",
                        "-v",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        f"color=c={color}:s=320x240:r=24:d=5.041667",
                        "-vf",
                        f"drawbox=x={12 + index * 8}:y=80:w=60:h=60:color=white:t=fill",
                        "-frames:v",
                        "121",
                        "-c:v",
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        str(temporary),
                    ],
                    check=True,
                    capture_output=True,
                    timeout=60,
                )
                validate_clip(temporary)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        clips.append(
            {
                "filename": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    manifest = {
        "version": 1,
        "synthetic": True,
        "clips": clips,
        "queries": [
            "A white square on a red background.",
            "A white square on a green background.",
            "A white square on a blue background.",
        ],
    }
    atomic_json(root / "manifest.json", manifest)
    return manifest


def main():
    """Generate fixtures or resume their upload and checked indexing in CDS."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--api-url")
    parser.add_argument("--bucket")
    parser.add_argument("--prefix", default="adaptive-sample-v1")
    parser.add_argument("--storage-secret", default="local-env")
    args = parser.parse_args()
    args.prefix = args.prefix.rstrip("/")
    key_prefix = args.prefix + "/" if args.prefix else ""
    if bool(args.api_url) != bool(args.bucket):
        parser.error("Provide both --api-url and --bucket for upload/index")
    manifest = generate(args.output)
    if not args.api_url:
        print(json.dumps({"generated": len(manifest["clips"]), "synthetic": True}))
        return

    import boto3
    from botocore.config import Config
    import requests

    # Uses the operator's normal AWS credential chain only for this seed tool.
    # The serving worker still requires explicit allowed storage credentials.
    s3 = boto3.client(
        "s3",
        endpoint_url=os.getenv("AWS_ENDPOINT_URL") or None,
        config=Config(signature_version="s3v4"),
    )
    session = requests.Session()
    if os.getenv("ADAPTIVE_ACCEPTANCE_API_KEY"):
        session.headers["Authorization"] = (
            "Bearer " + os.environ["ADAPTIVE_ACCEPTANCE_API_KEY"]
        )
    base = args.api_url.rstrip("/")

    def request(method, path, body=None):
        """Call the configured CDS API without logging response bodies or credentials."""
        response = session.request(
            method, base + path, json=body, timeout=600, allow_redirects=False
        )
        if not 200 <= response.status_code < 300:
            # Never print provider bodies or signed URLs.
            raise RuntimeError(f"CDS {method} returned HTTP {response.status_code}")
        return response.json() if response.content else {}

    state_path = args.output / "collection.json"
    identity = {
        "api_url": base,
        "bucket": args.bucket,
        "prefix": args.prefix,
        "storage_secret": args.storage_secret,
    }
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state["identity"] != identity:
            parser.error(
                "Saved collection belongs to different settings; use a new output directory"
            )
    else:
        # An interrupted collection creation is ambiguous; never create a second
        # collection automatically just because its response was lost.
        atomic_json(state_path, {"identity": identity, "creation_pending": True})
        collection = request(
            "POST",
            "/v1/collections",
            {
                "name": "Adaptive synthetic installation sample",
                "pipeline": "cosmos_video_search_milvus",
                "index_config": {"index_type": "FLAT", "metric_type": "IP"},
                "tags": {
                    "storage-template": f"s3://{args.bucket}/{key_prefix}{{{{filename}}}}",
                    "storage-secrets": args.storage_secret,
                },
            },
        )
        state = {
            "identity": identity,
            "collection_id": collection["collection"]["id"],
            "indexed": [],
        }
        atomic_json(state_path, state)
    if not state.get("collection_id"):
        parser.error(
            "Collection creation outcome is ambiguous; reconcile collection.json before retrying"
        )
    collection_id = state["collection_id"]
    for clip in manifest["clips"]:
        if clip["filename"] in state["indexed"]:
            continue
        key = key_prefix + clip["filename"]
        s3.upload_file(
            str(args.output / clip["filename"]),
            args.bucket,
            key,
            ExtraArgs={"ContentType": "video/mp4"},
        )
        # EA's explicit existence-check path removes the same document IDs before
        # reindexing. A replay after an ambiguous POST cannot append duplicates.
        request(
            "POST",
            f"/v1/collections/{collection_id}/documents?existence_check_mode=must",
            [
                {
                    "id": clip["filename"].removesuffix(".mp4"),
                    "content": base64.b64encode(
                        (args.output / clip["filename"]).read_bytes()
                    ).decode(),
                    "mime_type": "video/mp4",
                    "metadata": {"filename": clip["filename"]},
                }
            ],
        )
        state["indexed"].append(clip["filename"])
        atomic_json(state_path, state)
    request("POST", f"/v1/admin/collections/{collection_id}/flush", {})
    print(
        json.dumps(
            {
                "collection_id": collection_id,
                "indexed": len(state["indexed"]),
                "synthetic": True,
                "scope": "installation; not quality evaluation",
            }
        )
    )


if __name__ == "__main__":
    main()
