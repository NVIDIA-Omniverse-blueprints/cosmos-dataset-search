# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "network_probe", Path(__file__).parents[1] / "scripts/check-adaptive-network.py"
)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


@pytest.fixture
def server():
    """Serve a local probe fixture with model identity and redirect responses."""
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            """Record probe traffic and emit the requested deterministic HTTP response."""
            calls.append(self.path)
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "/credentials-must-not-arrive")
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"data": [{"id": "expected-model"}]}).encode())

        def log_message(self, *_):
            """Keep fixture request logs out of test output."""
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}", calls
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join()


def test_model_identity_and_no_credential_redirect(server):
    """Check model identity and prove redirects cannot forward credentials."""
    base, calls = server
    probe.http_probe(base + "/models", "private-key", "expected-model")
    with pytest.raises(ValueError):
        probe.http_probe(base + "/models", "private-key", "wrong-model")
    with pytest.raises(Exception):
        probe.http_probe(base + "/redirect", "private-key")
    assert calls == ["/models", "/models", "/redirect"]


def test_dependencies_and_media_are_real_socket_checks(server, monkeypatch, tmp_path):
    """Exercise TCP and media probes against a real local HTTP server."""
    base, _ = server
    for key in (
        "MILVUS_DOCUMENT_STORE_URI",
        "COSMOS_EMBED_NIM_URI",
        "CAPTION_PG_URL",
        "REFINEMENT_DB_URL",
    ):
        monkeypatch.setenv(key, base)
    monkeypatch.setenv("CAPTION_EMBED_PROVIDER", "qwen3")
    signed = tmp_path / "signed-url"
    signed.write_text(base + "/object?signature=private-signature")
    receipt = probe.check(True, signed)
    assert receipt["passed"] and receipt["media_checked"]
    assert len(receipt["checks"]) == 5
    assert "private-signature" not in json.dumps(receipt)


def test_failure_receipt_does_not_include_credentials(monkeypatch):
    """Keep credentials out of failed dependency receipts."""
    monkeypatch.setenv("CAPTION_PG_URL", "postgresql://user:private-password@[bad-host")
    receipt = probe.check(True)
    assert not receipt["passed"]
    assert "private-password" not in json.dumps(receipt)


@pytest.mark.parametrize("provider", [None, "", "nemotron3"])
def test_nemotron_health_uses_oss_path_without_inference(server, monkeypatch, provider):
    base, calls = server
    for key in (
        "MILVUS_DOCUMENT_STORE_URI",
        "COSMOS_EMBED_NIM_URI",
        "CAPTION_PG_URL",
        "REFINEMENT_DB_URL",
        "CAPTION_EMBED_NIM_URL",
    ):
        monkeypatch.setenv(key, base)
    if provider is None:
        monkeypatch.delenv("CAPTION_EMBED_PROVIDER", raising=False)
    else:
        monkeypatch.setenv("CAPTION_EMBED_PROVIDER", provider)
    receipt = probe.check(True)
    assert receipt["passed"]
    assert calls == ["/health"]
    monkeypatch.setenv("CAPTION_EMBED_NIM_URL", "invalid://private-host")
    assert not probe.check(True)["passed"]


@pytest.mark.parametrize("backend", ["lancedb", " LANCEDB "])
def test_lance_storage_probe_skips_milvus(server, monkeypatch, tmp_path, backend):
    base, _ = server
    monkeypatch.setenv("VECTOR_DB_BACKEND", backend)
    monkeypatch.setenv("LANCEDB_URI", str(tmp_path))
    monkeypatch.setenv("MILVUS_DOCUMENT_STORE_URI", "this-must-not-be-contacted")
    monkeypatch.delenv("CAPTION_EMBED_PROVIDER", raising=False)
    for key in (
        "COSMOS_EMBED_NIM_URI",
        "CAPTION_PG_URL",
        "REFINEMENT_DB_URL",
        "CAPTION_EMBED_NIM_URL",
    ):
        monkeypatch.setenv(key, base)
    receipt = probe.check(True)
    assert receipt["passed"]
    dependencies = {row["dependency"] for row in receipt["checks"]}
    assert "LANCEDB_URI" in dependencies
    assert "MILVUS_DOCUMENT_STORE_URI" not in dependencies
    assert not list(tmp_path.iterdir()), "Preflight must not create database files"


@pytest.mark.parametrize(
    "uri", ["", "relative/path", "s3://bucket/data", "/absent/data"]
)
def test_lance_probe_rejects_missing_or_remote_storage(monkeypatch, uri):
    monkeypatch.setenv("VECTOR_DB_BACKEND", "lancedb")
    monkeypatch.setenv("LANCEDB_URI", uri)
    receipt = probe.check(True)
    row = next(row for row in receipt["checks"] if row["dependency"] == "LANCEDB_URI")
    assert not row["passed"]
    assert row["error_type"] == "ValueError"


def test_lance_probe_rejects_inaccessible_directory(monkeypatch, tmp_path):
    monkeypatch.setenv("VECTOR_DB_BACKEND", "lancedb")
    monkeypatch.setenv("LANCEDB_URI", str(tmp_path))
    monkeypatch.setattr(probe.os, "access", lambda *_: False)
    receipt = probe.check(True)
    row = next(row for row in receipt["checks"] if row["dependency"] == "LANCEDB_URI")
    assert not row["passed"]
    assert row["error_type"] == "PermissionError"


def test_invalid_backend_does_not_fall_back_to_milvus(monkeypatch):
    monkeypatch.setenv("VECTOR_DB_BACKEND", "lancdb")
    receipt = probe.check(True)
    assert not receipt["passed"]
    dependencies = {row["dependency"] for row in receipt["checks"]}
    assert "VECTOR_DB_BACKEND" in dependencies
    assert "MILVUS_DOCUMENT_STORE_URI" not in dependencies
