# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate a real v4 model and CVDS using newly created fixture collections.

Run only against an explicitly selected disposable/test deployment. The script
creates two uniquely named collections and records their IDs and DELETE URLs
in the output JSON. Use --cleanup-on-success to delete only those collections
after validation; failures leave them available for inspection. Select --profile
av for the published AV weights; the default base profile remains unchanged.
"""

import argparse
import base64
import hashlib
import io
import json
import math
import time
from pathlib import Path
from uuid import uuid4

import requests
from PIL import Image, ImageDraw

TEXT_REVISION = "a713301b217d38485fb2204c808367d10bc3cc40"
# Keep this runner standalone so it can execute inside a deployed API container.
# Tests bind these pins to the production contract and artifact manifest.
PROFILES = {
    "base": {
        "model": "nvidia/c-radio-v4-h",
        "model_revision": "0057b339059c0b9e1b4ba996f975410ebbfdfcc8",
        "embedding_dim": 1536,
        "pipelines": [
            "cradio_simple_v4_image_search_milvus",
            "cradio_pyramid_v4_image_search_milvus",
        ],
    },
    "av": {
        "model": "nvidia/c-radio-v4-h-av",
        "model_revision": "2d825817ef75b12d7f20e44fa21b555cca94d63c",
        "embedding_dim": 512,
        "pipelines": [
            "cradio_simple_v4_finetuned_image_search_milvus",
            "cradio_pyramid_v4_finetuned_image_search_milvus",
        ],
    },
}


def validate_provenance(actual, expected):
    for key, value in expected.items():
        assert actual.get(key) == value, (key, actual.get(key), value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", required=True, help="CVDS base URL including /v1")
    parser.add_argument(
        "--model-api", required=True, help="C-RADIO v4 base URL including /v1"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=PROFILES, default="base")
    parser.add_argument(
        "--cleanup-on-success",
        action="store_true",
        help="Delete only the fixture collections created by this run after all checks pass",
    )
    args = parser.parse_args()
    args.api = args.api.rstrip("/")
    args.model_api = args.model_api.rstrip("/")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    profile = PROFILES[args.profile]
    dimension = profile["embedding_dim"]
    provenance = {
        "model": profile["model"],
        "model_revision": profile["model_revision"],
        "text_model_revision": TEXT_REVISION,
        "adaptor": "siglip2-g",
        "embedding_dim": dimension,
    }
    run_id = uuid4().hex[:12]
    report = {
        "fixture": "cradio-v4-synthetic-shapes-v1",
        "quality_claim": False,
        "run_id": run_id,
        "api": args.api,
        "model_api": args.model_api,
        "profile": args.profile,
        **provenance,
        "calls": [],
        "collections": [],
    }

    def call(base, method, path, payload=None, expected=200):
        start = time.monotonic()
        response = requests.request(method, base + path, json=payload, timeout=600)
        report["calls"].append(
            {
                "method": method,
                "path": path,
                "status": response.status_code,
                "seconds": round(time.monotonic() - start, 3),
            }
        )
        assert response.status_code == expected, (
            path,
            response.status_code,
            response.text[:3000],
        )
        return response.json()

    def validate(vector):
        assert len(vector) == dimension
        assert all(math.isfinite(v) for v in vector)
        norm = math.sqrt(sum(v * v for v in vector))
        assert abs(norm - 1) < 0.002, norm
        return norm

    docs = []
    for label, color, shape in [
        ("red-square", "red", "square"),
        ("blue-circle", "blue", "circle"),
    ]:
        im = Image.new("RGB", (256, 256), "white")
        draw = ImageDraw.Draw(im)
        if shape == "square":
            draw.rectangle((32, 32, 224, 224), fill=color)
        else:
            draw.ellipse((32, 32, 224, 224), fill=color)
        buffer = io.BytesIO()
        im.save(buffer, format="PNG")
        docs.append(
            {
                "id": label,
                "content": base64.b64encode(buffer.getvalue()).decode(),
                "mime_type": "image/png",
                "metadata": {"label": label},
            }
        )
    report["fixture_sha256"] = hashlib.sha256(
        json.dumps(docs, sort_keys=True).encode()
    ).hexdigest()
    uri = "data:image/png;base64," + docs[0]["content"]

    try:
        report["model_health"] = call(args.model_api, "GET", "/health/ready")
        report["model_metadata"] = call(args.model_api, "GET", "/metadata")
        metadata = report["model_metadata"]
        validate_provenance(
            {**metadata, "adaptor": metadata.get("default_adaptor")}, provenance
        )
        assert metadata["normalized"] is True
        for value in ["a red square on a white background", uri]:
            response = call(
                args.model_api,
                "POST",
                "/embeddings",
                {
                    "model": provenance["model"],
                    "adaptor": provenance["adaptor"],
                    "input": value,
                    "request_type": "query",
                },
            )
            validate_provenance(response, provenance)
            assert len(response["data"]) == 1
            validate(response["data"][0]["embedding"])
        for changes, expected_status in [
            ({"model": "nvidia/c-radio-v3-h"}, 400),
            ({"adaptor": "clip"}, 422),
        ]:
            call(
                args.model_api,
                "POST",
                "/embeddings",
                {"model": provenance["model"], "input": "a red square", **changes},
                expected=expected_status,
            )
        available = call(args.api, "GET", "/pipelines")
        report["pipelines"] = [
            {"name": p.get("name", p.get("id")), "enabled": p["enabled"]}
            for p in available["pipelines"]
        ]
        for pipeline in profile["pipelines"]:
            pyramid = "pyramid" in pipeline
            payload = {
                "name": "cradio-v4-smoke-"
                + args.profile
                + "-"
                + run_id
                + "-"
                + ("pyramid" if pyramid else "simple"),
                "pipeline": pipeline,
                "collection_config": {"consistency_level": "Strong"},
                "index_config": {"index_type": "FLAT", "metric_type": "IP"},
            }
            # The backend must provision the pyramid image_id schema itself.
            created = call(args.api, "POST", "/collections", payload)
            collection = created["collection"]
            cid = collection["id"]
            row = {
                "id": cid,
                "pipeline": pipeline,
                "provenance": collection["init_params"]["embedding_provenance"],
                "cleanup_url": args.api + f"/collections/{cid}",
                "deleted": False,
            }
            report["collections"].append(row)
            validate_provenance(row["provenance"], {**provenance, "pipeline": pipeline})
            row["upload"] = call(
                args.api, "POST", f"/collections/{cid}/documents", docs
            )
            call(args.api, "POST", f"/admin/collections/{cid}/flush")
            info = call(args.api, "GET", f"/collections/{cid}")
            row["stored_vectors"] = info["total_documents_count"]
            assert row["stored_vectors"] == (70 if pyramid else 2), info
            row["queries"] = []
            for query in [
                {"text": "a red square on a white background"},
                {"image": uri},
            ]:
                response = call(
                    args.api,
                    "POST",
                    f"/collections/{cid}/search",
                    {
                        "query": query,
                        "top_k": 2,
                        "generate_asset_url": False,
                        "reconstruct": True,
                    },
                )
                results = response["retrievals"]
                assert len(results) == 2, response
                assert {r["metadata"]["source_id"] for r in results} == {
                    "red-square",
                    "blue-circle",
                }
                expected_provenance = {
                    f"embedding_{key}": value
                    for key, value in {**provenance, "pipeline": pipeline}.items()
                }
                for result in results:
                    validate(result["embedding"])
                    validate_provenance(result["metadata"], expected_provenance)
                if "image" in query:
                    assert results[0]["metadata"]["source_id"] == "red-square"
                row["queries"].append(
                    {
                        "modality": next(iter(query)),
                        "results": [
                            {
                                "source_id": r["metadata"]["source_id"],
                                "score": r["score"],
                                "norm": validate(r["embedding"]),
                                "provenance": {
                                    key: r["metadata"][key]
                                    for key in expected_provenance
                                },
                            }
                            for r in results
                        ],
                    }
                )
            call(
                args.api,
                "POST",
                f"/collections/{cid}/search",
                {"query": {"embedding": [1.0] + [0.0] * (dimension - 1)}, "top_k": 1},
                expected=422,
            )
            call(
                args.api,
                "POST",
                f"/collections/{cid}/documents",
                [
                    {
                        "embedding": [1.0] + [0.0] * (dimension - 1),
                        "mime_type": "image/png",
                    }
                ],
                expected=422,
            )
        if args.cleanup_on_success:
            for row in report["collections"]:
                call(args.api, "DELETE", f"/collections/{row['id']}")
                row["deleted"] = True
        report["status"] = "passed"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = repr(error)
        raise
    finally:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
