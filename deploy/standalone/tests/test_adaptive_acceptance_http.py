# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise acceptance HTTP diagnostics and replay through a real local server."""

import json
import sys
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from threading import Thread

import pytest

from scripts.evals.adaptive_retrieval import acceptance


@contextmanager
def server(handler):
    """Run a loopback HTTP server and close its thread after each test."""
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)


def configure(monkeypatch, tmp_path, url=None):
    """Invoke the real CLI with isolated saved operation keys and two queries."""
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "acceptance",
            "--collection",
            "test",
            "--output",
            str(tmp_path),
            "--query",
            "first",
            "--query",
            "second",
        ],
    )
    if url is not None:
        sys.argv.extend(["--api-url", url])


@pytest.mark.parametrize(
    "url,expected_base",
    [
        (None, "http://127.0.0.1:8889"),
        ("http://127.0.0.1:8888", "http://127.0.0.1:8888"),
        ("http://127.0.0.1:18889/prefix/", "http://127.0.0.1:18889/prefix"),
    ],
)
def test_acceptance_submits_to_default_or_explicit_api_url(
    monkeypatch, tmp_path, url, expected_base
):
    """Compose defaults and explicit Helm/custom URLs reach the HTTP requests."""
    requested_urls = []

    def capture_request(opener, request, timeout):
        """Capture the real CLI request without contacting a running deployment."""
        requested_urls.append(request.full_url)
        raise acceptance.urllib.error.HTTPError(
            request.full_url, 503, "Unavailable", {}, BytesIO(b"{}")
        )

    monkeypatch.setattr(
        acceptance.urllib.request.OpenerDirector, "open", capture_request
    )
    configure(monkeypatch, tmp_path, url)
    with pytest.raises(RuntimeError, match="submission returned HTTP 503"):
        acceptance.main()
    assert set(requested_urls) == {
        expected_base + "/v1/collections/test/adaptive-search"
    }
    manifest = json.loads((tmp_path / "operations.json").read_text())
    assert manifest["api_url"] == expected_base


@pytest.mark.parametrize(
    "status,payload,message",
    [
        (503, b"", "submission returned HTTP 503"),
        (502, b"<html>PRIVATE_PROXY_DIAGNOSTIC</html>", "non-JSON HTTP 502"),
        (502, b"\xffPRIVATE_PROXY_DIAGNOSTIC", "non-JSON HTTP 502"),
        (503, b'{"error":"PRIVATE_PROXY_DIAGNOSTIC"}', "submission returned HTTP 503"),
        (200, b"not JSON", "non-JSON HTTP 200"),
    ],
)
def test_acceptance_errors_preserve_status_and_saved_keys(
    monkeypatch, tmp_path, status, payload, message
):
    """Ingress failures retain useful HTTP status without exposing response bodies."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            """Keep test traffic out of application output."""

        def do_POST(self):
            """Return the configured proxy response to both concurrent submissions."""
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(status)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    with server(Handler) as url:
        configure(monkeypatch, tmp_path, url)
        with pytest.raises(RuntimeError, match=message) as caught:
            acceptance.main()
    assert "PRIVATE_PROXY_DIAGNOSTIC" not in str(caught.value)
    assert len(json.loads((tmp_path / "operations.json").read_text())["keys"]) == 2


@pytest.mark.parametrize("video_collection", [None, "pyramidal"])
def test_acceptance_valid_json_flow_keeps_progress_results_and_replay(
    monkeypatch, tmp_path, video_collection
):
    """Successful submission/poll/result decoding still exercises the complete CLI."""
    polls, keys = {}, {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            """Keep test traffic out of application output."""

        def respond(self, status, body):
            """Write an ordinary JSON response with explicit length."""
            payload = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            """Return the same synthetic operation for every replayed key."""
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert body.get("multi_embedding") == (
                {"video_collection_id": video_collection} if video_collection else None
            )
            job = body["query"]
            key = self.headers["Idempotency-Key"]
            assert keys.setdefault(key, job) == job
            self.respond(
                202,
                {
                    "job_id": job,
                    "status_url": "/status/" + job,
                    "result_url": "/result/" + job,
                },
            )

        def do_GET(self):
            """Expose one running poll before each terminal result."""
            job = self.path.rsplit("/", 1)[-1]
            if self.path.startswith("/result/"):
                self.respond(
                    200,
                    {
                        "adaptive_ranking": list(range(10)),
                        "protocol": acceptance.PROTOCOL,
                        "multi_embedding": (
                            {"video_collection_id": video_collection}
                            if video_collection
                            else None
                        ),
                        "retrieval_receipts": {
                            branch: {
                                "collection_id": collection,
                                "embedding": embedding,
                                "options": {"video_collection_id": video_collection},
                                "clip_ids": [str(i) for i in range(10)],
                            }
                            for branch, collection, embedding in (
                                ("text", "test", "nemotron3_caption"),
                                ("video", video_collection, "pyramidal_ce1"),
                            )
                        },
                    },
                )
            else:
                polls[job] = polls.get(job, 0) + 1
                self.respond(
                    200,
                    {
                        "job_id": job,
                        "status": "running" if polls[job] == 1 else "completed",
                        "heartbeat_at": polls[job],
                        "elapsed_seconds": polls[job],
                        "progress": {"generated_videos": 1},
                    },
                )

    monkeypatch.setattr(acceptance.time, "sleep", lambda _: None)
    with server(Handler) as url:
        configure(monkeypatch, tmp_path, url)
        if video_collection:
            sys.argv.extend(["--video-collection", video_collection])
        assert acceptance.main() == 0
        manifest = json.loads((tmp_path / "operations.json").read_text())
        assert manifest["video_collection"] == video_collection
        old_keys = manifest["keys"]
        # Resume validates both collection identities before sending any requests.
        if video_collection:
            sys.argv[-1] = "different-pyramid"
        else:
            sys.argv.extend(["--video-collection", "pyramidal"])
        with pytest.raises(SystemExit):
            acceptance.main()
        assert (
            json.loads((tmp_path / "operations.json").read_text())["keys"] == old_keys
        )
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["passed"] and summary["same_key_replay_passed"]
    assert summary["max_simultaneously_running"] == 2
    assert len(keys) == 2


@pytest.mark.parametrize(
    "bad", ["wrong_collection", "wrong_embedding", "missing", "duplicate_ids"]
)
def test_multi_embedding_acceptance_rejects_incomplete_or_wrong_receipts(bad):
    options = {"video_collection_id": "pyramid"}
    receipts = {
        branch: {
            "collection_id": collection,
            "embedding": embedding,
            "options": options,
            "clip_ids": [str(i) for i in range(10)],
        }
        for branch, collection, embedding in (
            ("text", "captions", "nemotron3_caption"),
            ("video", "pyramid", "pyramidal_ce1"),
        )
    }
    body = {"multi_embedding": options, "retrieval_receipts": receipts}
    assert acceptance.multi_embedding_matches(body, "captions", "pyramid")
    if bad == "missing":
        del receipts["video"]
    elif bad == "wrong_collection":
        receipts["video"]["collection_id"] = "other"
    elif bad == "wrong_embedding":
        receipts["text"]["embedding"] = "qwen3"
    else:
        receipts["video"]["clip_ids"] = ["duplicate"] * 10
    assert not acceptance.multi_embedding_matches(body, "captions", "pyramid")
