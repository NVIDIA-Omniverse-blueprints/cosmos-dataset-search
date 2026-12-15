# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Artifact integrity and offline preparation tests without GPU/network access."""

import hashlib
import importlib.util
import io
import json
import os
import stat
import tarfile
import tempfile
import traceback
import unittest
import urllib.error
import urllib.request
import urllib.response
from contextlib import contextmanager, redirect_stdout
from email.message import Message
from itertools import product
from pathlib import Path
from unittest.mock import patch

PREPARATION = Path(__file__).resolve().parents[1] / "scripts/prepare_models.py"
SPEC = importlib.util.spec_from_file_location("cradio_build_preparation", PREPARATION)
preparation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preparation)
checked_path = preparation.checked_path
fetch_artifact = preparation.fetch_artifact
prepare = preparation.prepare
unpack_source = preparation.unpack_source
HF_URL = "https://huggingface.co/org/model/resolve/pinned/weights.bin"
TEST_TOKEN = "hf_test_download_secret"


def record_for(path, data):
    return {
        "path": path,
        "url": "https://example.invalid/pinned/artifact",
        "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def source_archive(files):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for path, value in files.items():
            member = tarfile.TarInfo(path)
            member.size = len(value)
            archive.addfile(member, io.BytesIO(value))
    return buffer.getvalue()


class ScriptedHTTPSHandler(urllib.request.HTTPSHandler):
    """Exercise urllib's real redirect processing without opening any sockets."""

    def __init__(self, responses):
        super().__init__()
        self.responses = list(responses)
        self.requests = []

    def https_open(self, request):
        self.requests.append(request)
        code, headers, data = self.responses.pop(0)
        message = Message()
        for key, value in headers.items():
            message[key] = value
        response = urllib.response.addinfourl(
            io.BytesIO(data), message, request.full_url, code
        )
        response.msg = "scripted response"
        return response


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        environment = patch.dict(os.environ, {"HF_TOKEN": ""})
        environment.start()
        self.addCleanup(environment.stop)

    @contextmanager
    def authenticated_downloads(self, responses):
        transport = ScriptedHTTPSHandler(responses)
        build_opener = urllib.request.build_opener
        with (
            patch.dict(os.environ, {"HF_TOKEN": TEST_TOKEN}),
            patch(
                "urllib.request.build_opener",
                side_effect=lambda *handlers: build_opener(
                    urllib.request.ProxyHandler({}), transport, *handlers
                ),
            ),
            patch(
                "urllib.request.urlopen", side_effect=AssertionError("Unexpected I/O")
            ),
            patch("time.sleep"),
        ):
            yield transport

    def test_download_checks_digest_and_does_not_repeat_verified_download(self):
        data = b"pinned checkpoint bytes"
        record = record_for("models/weights.bin", data)
        with patch("urllib.request.urlopen", return_value=io.BytesIO(data)) as call:
            path = fetch_artifact(self.root, record)
            self.assertEqual(path.read_bytes(), data)
            fetch_artifact(self.root, record)
            self.assertEqual(call.call_count, 1)

    def test_wrong_checksum_never_publishes_partial_artifact(self):
        record = record_for("models/weights.bin", b"good")
        with patch("urllib.request.urlopen", return_value=io.BytesIO(b"evil")):
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                fetch_artifact(self.root, record)
        self.assertFalse((self.root / "models/weights.bin").exists())
        self.assertFalse(list((self.root / "models").glob(".download-*")))

    def test_corrupt_cached_artifact_is_rejected_without_network(self):
        (self.root / "weights.bin").write_bytes(b"wrong")
        with patch("urllib.request.urlopen") as call:
            with self.assertRaisesRegex(ValueError, "size mismatch"):
                fetch_artifact(self.root, record_for("weights.bin", b"expected"))
            call.assert_not_called()

    def test_verify_only_missing_artifact_never_downloads(self):
        record = record_for("weights.bin", b"x")
        record["url"] = HF_URL
        with (
            patch.dict(os.environ, {"HF_TOKEN": TEST_TOKEN}),
            patch("urllib.request.urlopen") as call,
            patch("urllib.request.build_opener") as opener,
        ):
            with self.assertRaisesRegex(ValueError, "Missing artifact"):
                fetch_artifact(self.root, record, True)
            call.assert_not_called()
            opener.assert_not_called()

    def test_hugging_face_without_hf_token_remains_anonymous(self):
        record = record_for("weights.bin", b"weights")
        record["url"] = HF_URL
        with (
            patch.dict(os.environ, {"HUGGING_FACE_HUB_TOKEN": TEST_TOKEN}),
            patch(
                "urllib.request.urlopen", return_value=io.BytesIO(b"weights")
            ) as call,
            patch("urllib.request.build_opener") as opener,
        ):
            fetch_artifact(self.root, record)
        self.assertIsNone(call.call_args.args[0].get_header("Authorization"))
        opener.assert_not_called()

    def test_token_is_only_sent_to_exact_https_hugging_face_origin(self):
        for index, url in enumerate(
            (
                HF_URL,
                "https://huggingface.co:443/weights",
                "https://HUGGINGFACE.CO/weights",
            )
        ):
            with self.subTest(url=url):
                record = record_for(f"weights-{index}.bin", b"weights")
                record["url"] = url
                with self.authenticated_downloads([(200, {}, b"weights")]) as transport:
                    fetch_artifact(self.root, record)
                self.assertEqual(
                    transport.requests[0].get_header("Authorization"),
                    f"Bearer {TEST_TOKEN}",
                )
        for index, url in enumerate(
            (
                "https://example.invalid/weights",
                "https://huggingface.co.example.invalid/weights",
                "https://cdn.huggingface.co/weights",
                "https://huggingface.co:444/weights",
                "https://user@huggingface.co/weights",
                "https://huggingface.co@other.invalid/weights",
            )
        ):
            with self.subTest(url=url):
                record = record_for(f"anonymous-{index}.bin", b"weights")
                record["url"] = url
                with (
                    patch.dict(os.environ, {"HF_TOKEN": TEST_TOKEN}),
                    patch(
                        "urllib.request.urlopen", return_value=io.BytesIO(b"weights")
                    ) as call,
                    patch("urllib.request.build_opener") as opener,
                ):
                    fetch_artifact(self.root, record)
                self.assertIsNone(call.call_args.args[0].get_header("Authorization"))
                opener.assert_not_called()

    def test_redirects_keep_same_origin_auth_and_strip_cross_origin_auth(self):
        for code in (301, 302, 303, 307, 308):
            with self.subTest(code=code):
                record = record_for(f"weights-{code}.bin", b"weights")
                record["url"] = HF_URL
                responses = [
                    (code, {"Location": "/same-origin"}, b""),
                    (code, {"Location": "https://cdn.example.invalid/weights"}, b""),
                    (code, {"Location": HF_URL + "?returned=1"}, b""),
                    (200, {}, b"weights"),
                ]
                with self.authenticated_downloads(responses) as transport:
                    fetch_artifact(self.root, record)
                self.assertEqual(
                    [req.get_header("Authorization") for req in transport.requests],
                    [f"Bearer {TEST_TOKEN}", f"Bearer {TEST_TOKEN}", None, None],
                )

    def test_redirect_to_different_hugging_face_port_drops_auth(self):
        record = record_for("weights.bin", b"weights")
        record["url"] = HF_URL
        responses = [
            (302, {"Location": "https://huggingface.co:444/weights"}, b""),
            (200, {}, b"weights"),
        ]
        with self.authenticated_downloads(responses) as transport:
            fetch_artifact(self.root, record)
        self.assertIsNone(transport.requests[-1].get_header("Authorization"))

    def test_authenticated_redirect_chain_never_downgrades_to_http(self):
        record = record_for("weights.bin", b"weights")
        record["url"] = HF_URL
        for code, via_cdn in product((302, 308), (False, True)):
            with self.subTest(code=code, via_cdn=via_cdn):
                redirects = []
                if via_cdn:
                    redirects.append(
                        (code, {"Location": "https://cdn.example.invalid/weights"}, b"")
                    )
                redirects.append(
                    (code, {"Location": "http://huggingface.co/weights"}, b"")
                )
                with (
                    self.authenticated_downloads(redirects * 3) as transport,
                    patch("urllib.request.HTTPHandler.http_open") as insecure,
                ):
                    with self.assertRaises(urllib.error.URLError):
                        fetch_artifact(self.root, record)
                    insecure.assert_not_called()
                self.assertEqual(len(transport.requests), len(redirects) * 3)
                self.assertFalse((self.root / "weights.bin").exists())

    def test_permanent_redirect_loops_are_bounded(self):
        record = record_for("weights.bin", b"weights")
        record["url"] = HF_URL
        # urllib permits four repeats, followed by one request that detects the
        # loop; fetch_artifact retries the failed download three times.
        responses = [(308, {"Location": HF_URL}, b"")] * 15
        with self.authenticated_downloads(responses) as transport:
            with self.assertRaisesRegex(urllib.error.URLError, "HTTP 308"):
                fetch_artifact(self.root, record)
        self.assertEqual(len(transport.requests), 15)
        self.assertFalse((self.root / "weights.bin").exists())

    def test_authenticated_errors_do_not_expose_token_in_tracebacks(self):
        record = record_for("weights.bin", b"weights")
        record["url"] = HF_URL
        errors = [
            urllib.error.HTTPError(HF_URL, 401, TEST_TOKEN, {}, None),
            urllib.error.URLError(TEST_TOKEN),
            ValueError(f"Invalid header value: Bearer {TEST_TOKEN}"),
            TimeoutError(TEST_TOKEN),
        ]
        for error in errors:
            with self.subTest(error_type=type(error).__name__):
                with (
                    patch.dict(os.environ, {"HF_TOKEN": TEST_TOKEN}),
                    patch("urllib.request.build_opener") as opener,
                    patch("time.sleep"),
                    redirect_stdout(io.StringIO()) as output,
                ):
                    opener.return_value.open.side_effect = error
                    try:
                        fetch_artifact(self.root, record)
                    except urllib.error.URLError:
                        formatted = traceback.format_exc()
                    else:
                        self.fail("Download should fail")
                self.assertNotIn(TEST_TOKEN, formatted + output.getvalue())
                self.assertIn("Authenticated Hugging Face download failed", formatted)
                if isinstance(error, urllib.error.HTTPError):
                    self.assertIn("HTTP 401", formatted)
                self.assertFalse(list(self.root.glob(".download-*")))

    def test_authenticated_preparation_does_not_persist_token_and_verifies_offline(
        self,
    ):
        source_bytes = source_archive({"RADIO/hubconf.py": b"# pinned source\n"})
        source = record_for("provenance/source.tar.gz", source_bytes)
        source.update(url=HF_URL + "/source", revision="a" * 40, archive_prefix="RADIO")
        artifact = record_for("models/weights.bin", b"weights")
        artifact["url"] = HF_URL
        manifest = self.root / "manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "source": source,
                    "artifacts": [artifact],
                    "hf_snapshots": [{"repo": "org/model", "revision": "b" * 40}],
                }
            )
        )
        output_directory = self.root / "prepared"
        with (
            self.authenticated_downloads(
                [(200, {}, source_bytes), (200, {}, b"weights")]
            ) as transport,
            redirect_stdout(io.StringIO()) as output,
        ):
            receipt = prepare(manifest, output_directory)
        self.assertEqual(len(transport.requests), 2)
        self.assertNotIn(TEST_TOKEN, json.dumps(receipt) + output.getvalue())
        for path in output_directory.rglob("*"):
            if path.is_file():
                self.assertNotIn(TEST_TOKEN.encode(), path.read_bytes())
        with (
            patch.dict(os.environ, {"HF_TOKEN": TEST_TOKEN}),
            patch("urllib.request.urlopen") as anonymous,
            patch("urllib.request.build_opener") as authenticated,
        ):
            self.assertEqual(prepare(manifest, output_directory, True), receipt)
            self.assertEqual(prepare(manifest, output_directory), receipt)
            anonymous.assert_not_called()
            authenticated.assert_not_called()

    def test_paths_cannot_escape_output(self):
        for relative in ("../outside", "/absolute", "models/../../outside"):
            with self.subTest(relative=relative):
                with self.assertRaises(ValueError):
                    checked_path(self.root, relative)
        (self.root / "escape").symlink_to(self.root.parent, target_is_directory=True)
        with self.assertRaises(ValueError):
            checked_path(self.root, "escape/outside")

    def test_source_archive_rejects_traversal_and_links(self):
        archive = self.root / "source.tar.gz"
        archive.write_bytes(source_archive({"RADIO/../../outside": b"bad"}))
        with self.assertRaisesRegex(ValueError, "Unsafe source archive path"):
            unpack_source(archive, self.root / "radio", "RADIO")
        with tarfile.open(archive, "w:gz") as output:
            member = tarfile.TarInfo("RADIO/link")
            member.type = tarfile.SYMTYPE
            member.linkname = "/etc/passwd"
            output.addfile(member)
        with self.assertRaisesRegex(ValueError, "link or device"):
            unpack_source(archive, self.root / "radio", "RADIO")

    def test_complete_preparation_and_offline_verification_detect_source_tamper(self):
        source_bytes = source_archive({"RADIO/hubconf.py": b"# pinned source\n"})
        source = record_for("provenance/source.tar.gz", source_bytes)
        source.update(revision="a" * 40, archive_prefix="RADIO")
        artifact = record_for("models/weights.bin", b"weights")
        manifest = {
            "schema_version": 1,
            "source": source,
            "artifacts": [artifact],
            "hf_snapshots": [{"repo": "org/model", "revision": "b" * 40}],
        }
        path = self.root / "manifest.json"
        path.write_text(json.dumps(manifest))
        responses = [io.BytesIO(source_bytes), io.BytesIO(b"weights")]
        with patch("urllib.request.urlopen", side_effect=responses):
            receipt = prepare(path, self.root / "prepared")
        self.assertEqual(len(receipt["artifacts"]), 2)
        for artifact in receipt["artifacts"]:
            prepared = self.root / "prepared" / artifact["path"]
            self.assertEqual(stat.S_IMODE(prepared.stat().st_mode), 0o644)
        with patch("urllib.request.urlopen") as call:
            self.assertEqual(prepare(path, self.root / "prepared", True), receipt)
            call.assert_not_called()
        (self.root / "prepared/radio/hubconf.py").write_text("changed")
        with self.assertRaisesRegex(ValueError, "Source file mismatch"):
            prepare(path, self.root / "prepared", True)

    def test_reused_output_removes_stale_radio_source_without_redownloading(self):
        archive = self.root / "source.tar.gz"
        archive.write_bytes(source_archive({"RADIO/hubconf.py": b"# pinned\n"}))
        source = record_for("source.tar.gz", archive.read_bytes())
        source.update(revision="a" * 40, archive_prefix="RADIO")
        manifest = self.root / "manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "source": source,
                    "artifacts": [],
                    "hf_snapshots": [],
                }
            )
        )
        radio = self.root / "radio"
        (radio / "stale_package").mkdir(parents=True)
        (radio / "stale_package/__init__.py").write_text("untrusted old code")
        with patch("urllib.request.urlopen") as download:
            prepare(manifest, self.root)
            self.assertEqual(
                {p.relative_to(radio).as_posix() for p in radio.rglob("*")},
                {"hubconf.py"},
            )
            prepare(manifest, self.root, True)
            download.assert_not_called()

    def test_verify_only_rejects_unexpected_source_entries(self):
        archive = self.root / "source.tar.gz"
        archive.write_bytes(source_archive({"RADIO/hubconf.py": b"# pinned\n"}))
        radio = self.root / "radio"
        unpack_source(archive, radio, "RADIO")
        for kind in ("file", "directory", "symlink"):
            with self.subTest(kind=kind):
                extra = radio / "untracked"
                if kind == "file":
                    extra.write_text("untrusted code")
                elif kind == "directory":
                    extra.mkdir()
                else:
                    extra.symlink_to(radio / "hubconf.py")
                with self.assertRaisesRegex(ValueError, "Unexpected source"):
                    unpack_source(archive, radio, "RADIO", True)
                if kind == "directory":
                    extra.rmdir()
                else:
                    extra.unlink()

    def test_source_symlink_cannot_satisfy_exact_verification(self):
        archive = self.root / "source.tar.gz"
        archive.write_bytes(source_archive({"RADIO/hubconf.py": b"# pinned\n"}))
        radio = self.root / "radio"
        unpack_source(archive, radio, "RADIO")
        (self.root / "outside.py").write_bytes(b"# pinned\n")
        (radio / "hubconf.py").unlink()
        (radio / "hubconf.py").symlink_to(self.root / "outside.py")
        with self.assertRaises(ValueError):
            unpack_source(archive, radio, "RADIO", True)


if __name__ == "__main__":
    unittest.main()
