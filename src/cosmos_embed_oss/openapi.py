# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OpenAPI contract for the existing Cosmos Embed HTTP service."""

GET_ENDPOINTS = {
    "/health": ("Legacy readiness check", "Health", True),
    "/v1/health/live": ("Process liveness", "Health", False),
    "/v1/health/ready": ("Model readiness", "Health", True),
    "/v1/models": ("Available embedding model", "Object", False),
    "/v1/metadata": ("Model service metadata", "Object", True),
    "/v1/license": ("Model service license", "Object", True),
    "/v1/manifest": ("Model service manifest", "Object", True),
    "/health/metrics": ("JSON service metrics", "Object", False),
    "/v1/health/metrics": ("JSON service metrics", "Object", False),
    "/v1/metrics": ("Prometheus service metrics", "text", False),
}
DOCUMENT_ENDPOINTS = {"/openapi.json", "/v1/openapi.json"}
LOGGED_ENDPOINTS = set(GET_ENDPOINTS) | DOCUMENT_ENDPOINTS | {"/v1/embeddings"}


def document(*, model: str, version: str, max_batch_size: int) -> dict:
    """Return a schema without initializing the model or accessing its files."""

    def response(description, schema):
        content_type = "text/plain" if schema == "text" else "application/json"
        shape = (
            {"type": "string"}
            if schema == "text"
            else {"$ref": f"#/components/schemas/{schema}"}
        )
        return {
            "description": description,
            "content": {content_type: {"schema": shape}},
        }

    def input_value(items, limit=max_batch_size):
        return {
            "oneOf": [
                items,
                {"type": "array", "items": items, "minItems": 1, "maxItems": limit},
            ]
        }

    def mode(request_type, inputs):
        return {
            "properties": {"request_type": {"enum": [request_type]}, "input": inputs}
        }

    def full_video(token):
        return {"type": "string", "pattern": rf"^data:video/[^;,\s]+;{token},.+$"}

    def video_frames(token):
        # The existing CE1 request parser requires exactly eight frame payloads.
        frames = r"\s*[^,\s{}]+(?:\s*,\s*[^,\s{}]+){7}\s*"
        return {
            "type": "string",
            "pattern": rf"^data:video_frames/[A-Za-z0-9-]+;{token},(?:\{{{frames}\}}|{frames})$",
        }

    text_input = {"type": "string", "not": {"pattern": r"^data:video(?:_frames)?/"}}
    presigned_video = {
        "oneOf": [full_video("presigned_url"), video_frames("presigned_url")]
    }
    base64_frames = video_frames("base64")
    query_video = {"oneOf": [presigned_video, base64_frames, full_video("base64")]}
    request_modes = [
        mode("bulk_text", input_value(text_input)),
        mode(
            "bulk_video",
            {
                # A batch cannot mix base64 frames with presigned inputs;
                # full videos in bulk mode must use presigned URLs.
                "oneOf": [input_value(presigned_video), input_value(base64_frames)],
            },
        ),
        mode(
            "query",
            {"oneOf": [input_value(text_input), input_value(query_video, limit=1)]},
        ),
    ]

    paths = {}
    for path, (summary, schema, can_fail) in GET_ENDPOINTS.items():
        responses = {"200": response(summary, schema)}
        if can_fail:
            responses["503"] = response("Service unavailable", "Error")
        paths[path] = {"get": {"summary": summary, "responses": responses}}
    paths["/v1/embeddings"] = {
        "post": {
            "summary": "Generate text or video embeddings",
            "requestBody": {
                "required": True,
                "content": {
                    "application/json": {
                        "schema": {"$ref": "#/components/schemas/EmbeddingsRequest"}
                    }
                },
            },
            "responses": {
                "200": response("Embedding vectors and usage", "Object"),
                **{
                    str(code): response(description, "Error")
                    for code, description in {
                        400: "Malformed JSON or HTTP body",
                        408: "Body read deadline exceeded",
                        413: "Request body too large",
                        422: "Invalid embedding input",
                        500: "Embedding execution failed",
                        502: "Media download failed",
                        503: "Model unavailable or service capacity exhausted",
                    }.items()
                },
            },
        }
    }
    return {
        "openapi": "3.0.3",
        "info": {"title": "Cosmos Embed API", "version": version},
        "servers": [{"url": "/"}],
        "paths": paths,
        "components": {
            "schemas": {
                "Object": {"type": "object", "additionalProperties": True},
                "Health": {
                    "type": "object",
                    "required": ["object", "message", "status"],
                    "properties": {
                        "object": {"type": "string"},
                        "message": {"type": "string"},
                        "status": {"type": "string", "enum": ["ready"]},
                    },
                    "additionalProperties": True,
                },
                "Error": {
                    "type": "object",
                    "required": ["error"],
                    "properties": {
                        "error": {
                            "type": "object",
                            "required": ["type", "detail", "status_code"],
                            "properties": {
                                "type": {"type": "string"},
                                "detail": {"type": "string"},
                                "status_code": {"type": "integer"},
                            },
                        }
                    },
                },
                "EmbeddingsRequest": {
                    "type": "object",
                    "oneOf": request_modes,
                    "required": ["input", "model", "request_type"],
                    "additionalProperties": False,
                    "properties": {
                        "input": {},
                        "model": {"type": "string", "enum": [model]},
                        "request_type": {
                            "type": "string",
                            "enum": ["query", "bulk_text", "bulk_video"],
                        },
                        "encoding_format": {
                            "type": "string",
                            "enum": ["float", "base64"],
                            "default": "float",
                        },
                    },
                },
            }
        },
    }
