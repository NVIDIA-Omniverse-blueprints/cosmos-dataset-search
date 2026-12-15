# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Candidate S3 references retain escapes until the media reader decodes them."""

import ast
import os
import re
from io import BytesIO
from pathlib import Path
from typing import Any, Optional
from unittest.mock import Mock
from urllib.parse import unquote, urlparse

import pytest

from src.visual_search.common import media_access as media


@pytest.fixture(scope="module")
def canonical_media_uri():
    # Exercise the shipped pure URI helpers without importing GPU/model-serving
    # dependencies, so this regression runs in the local packaging test target.
    source = Path(__file__).resolve().parents[3] / "src/visual_search/v1/apis/search.py"
    names = {
        "_has_unresolved_placeholder",
        "_resolve_storage_template",
        "_canonical_media_uri",
    }
    tree = ast.parse(source.read_text())
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert {node.name for node in functions} == names
    namespace = {
        "os": os,
        "re": re,
        "unquote": unquote,
        "urlparse": urlparse,
        "Any": Any,
        "Dict": dict,
        "Optional": Optional,
    }
    exec(  # noqa: S102 - compile only the repository helpers selected above.
        compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"),
        namespace,
    )
    return namespace["_canonical_media_uri"]


@pytest.mark.parametrize(
    "origin",
    [
        "https://test-bucket.s3.us-east-1.amazonaws.com/",
        "https://s3.us-east-1.amazonaws.com/test-bucket/",
        "http://localstack:4566/test-bucket/",
        "s3://test-bucket/",
    ],
)
@pytest.mark.parametrize(
    "encoded_key,key",
    [
        ("clips/MSR%20VTT/video%20one.mp4", "clips/MSR VTT/video one.mp4"),
        ("clips/literal%2520.mp4", "clips/literal%20.mp4"),
        ("clips/100%25.mp4", "clips/100%.mp4"),
        ("clips/a%23b%3Fc.mp4", "clips/a#b?c.mp4"),
        ("clips/a+b.mp4", "clips/a+b.mp4"),
        ("clips/caf%C3%A9.mp4", "clips/café.mp4"),
    ],
)
def test_candidate_can_be_read_and_presigned(
    canonical_media_uri, monkeypatch, origin, encoded_key, key
):
    source_url = origin + encoded_key
    if origin.startswith(("https:", "http:")):
        source_url += "?X-Amz-Signature=expired"
    uri = canonical_media_uri({"source_url": source_url}, None)
    assert uri == "s3://test-bucket/" + encoded_key
    assert media.s3_get_object_parameters(uri) == {"Bucket": "test-bucket", "Key": key}
    descriptor = {"uri": uri, "mime_type": "video/mp4", "storage_secrets": "local-env"}
    env = {
        media.S3_ALLOWLIST_ENV: "s3://test-bucket/clips/",
        media.CREDENTIALS_ALLOWLIST_ENV: "local-env",
    }
    credentials = media.AwsStorageCredentials("example", "example")
    monkeypatch.setattr(
        media, "resolve_storage_credentials", lambda *a, **kw: credentials
    )
    client = Mock()
    client.get_object.return_value = {"Body": BytesIO(b"video"), "ContentLength": 5}
    client.generate_presigned_url.return_value = (
        "https://test-bucket.s3.amazonaws.com/signed?signature=example"
    )
    monkeypatch.setattr(media, "create_s3_client", lambda *a, **kw: client)
    assert media._read_refinement_media_payload(descriptor, environ=env) == b"video"
    client.get_object.assert_called_once_with(Bucket="test-bucket", Key=key)
    assert (
        media.resolve_refinement_media_url(descriptor, environ=env)
        == client.generate_presigned_url.return_value
    )
    assert client.generate_presigned_url.call_args.kwargs["Params"] == {
        "Bucket": "test-bucket",
        "Key": key,
    }
    # Preserving escapes must not weaken prefix authorization.
    env[media.S3_ALLOWLIST_ENV] = "s3://test-bucket/other/"
    with pytest.raises(media.MediaLocationNotAllowedError):
        media._read_refinement_media_payload(descriptor, environ=env)
    assert client.get_object.call_count == 1


@pytest.mark.parametrize(
    "encoded_key",
    [
        "clips/bad%00.mp4",
        "clips/bad%0A.mp4",
        "clips/%2e%2e/private.mp4",
        "clips/bad%zz.mp4",
    ],
)
def test_invalid_candidate_still_fails_closed(canonical_media_uri, encoded_key):
    uri = canonical_media_uri(
        {"source_url": "https://test-bucket.s3.amazonaws.com/" + encoded_key}, None
    )
    with pytest.raises(media.InvalidMediaDescriptorError):
        media.parse_s3_uri(uri)


def test_encoded_storage_template_is_preserved(canonical_media_uri):
    uri = canonical_media_uri(
        {"filename": "video%20one.mp4"}, "s3://test-bucket/MSR%20VTT/{{filename}}"
    )
    assert media.s3_get_object_parameters(uri) == {
        "Bucket": "test-bucket",
        "Key": "MSR VTT/video one.mp4",
    }
