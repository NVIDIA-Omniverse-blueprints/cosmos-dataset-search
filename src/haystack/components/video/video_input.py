# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Materialize pyramidal video inputs without giving media tools network access."""

import base64
import binascii
import http.client
import io
import math
import os
import re
import time
from pathlib import Path
from typing import Tuple
from urllib.parse import urlsplit

VIDEO_ALLOWED_ORIGINS_ENV = "COSMOS_PYRAMID_VIDEO_ALLOWED_ORIGINS"
MAX_VIDEO_BYTES = 512 * 1024 * 1024
_DOWNLOAD_CHUNK_BYTES = 64 * 1024
_VIDEO_DATA_RE = re.compile(
    r"^data:video/[A-Za-z0-9.+-]+;(?P<encoding>base64|presigned_url),(?P<value>.+)$"
)
# Keep test doubles local to this module. Replacing http.client's classes
# globally can break libraries that subclass them during a later import.
_HTTPConnection = http.client.HTTPConnection
_HTTPSConnection = http.client.HTTPSConnection


class VideoInputNotFoundError(ValueError):
    """An approved video URL returned a definitive missing-resource response."""


def _origin(url: str, *, configured: bool = False) -> Tuple[str, str, int]:
    """Compare full origins, never suffixes or caller-provided metadata."""
    invalid = (
        "Invalid configured pyramidal video origin"
        if configured
        else "Invalid pyramidal video URL"
    )
    if (
        not url
        or any(ord(char) <= 32 or ord(char) == 127 for char in url)
        or "\\" in url
    ):
        raise ValueError(invalid)
    try:
        parsed = urlsplit(url)
        host = parsed.hostname
        port = parsed.port
        if (
            parsed.scheme not in {"http", "https"}
            or not host
            or parsed.username is not None
            or parsed.password is not None
            or parsed.fragment
            or "#" in url
            or "%" in host
            or configured
            and (parsed.path not in {"", "/"} or parsed.query or "?" in url)
        ):
            raise ValueError(invalid)
        host = host.encode("ascii").decode("ascii").lower()
        port = port if port is not None else (443 if parsed.scheme == "https" else 80)
        if not 1 <= port <= 65535:
            raise ValueError(invalid)
        return parsed.scheme, host, port
    except (ValueError, UnicodeError):
        raise ValueError(invalid) from None


def _require_allowed_url(url: str) -> None:
    """Only deployment configuration can authorize a download origin.

    Configured endpoints may intentionally be private (for example LocalStack).
    Exact scheme/host/port matching prevents input from selecting another host;
    no DNS-derived address, document metadata, or wildcard grants permission.
    """
    origin = _origin(url)
    configured_origins = [
        value.strip()
        for value in os.environ.get(VIDEO_ALLOWED_ORIGINS_ENV, "").split(",")
        if value.strip()
    ]
    for setting in ("AWS_ENDPOINT_URL_S3", "AWS_ENDPOINT_URL"):
        if os.environ.get(setting):
            configured_origins.append(os.environ[setting])
    allowed = {_origin(value, configured=True) for value in configured_origins}
    if origin not in allowed:
        raise ValueError(
            "Pyramidal video URL origin is not allowed; configure "
            f"{VIDEO_ALLOWED_ORIGINS_ENV} or use base64 video input"
        )


class _DeadlineReader(io.RawIOBase):
    """Limit each socket read to the remaining budget, including HTTP headers."""

    def __init__(self, raw, sock, deadline):
        self.raw = raw
        self.sock = sock
        self.deadline = deadline

    def readable(self):
        return True

    def readinto(self, buffer):
        self.sock.settimeout(_remaining_time(self.deadline))
        return self.raw.readinto(buffer)

    def close(self):
        self.raw.close()
        super().close()


def _remaining_time(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Pyramidal video download timed out")
    return remaining


class _DeadlineSocket:
    """Give http.client a buffered reader with an absolute I/O deadline."""

    def __init__(self, sock, deadline):
        self.sock = sock
        self.deadline = deadline

    def makefile(self, mode):
        # A real socket file retains ownership while HTTPConnection closes a
        # Connection: close socket before the response body has been read.
        raw = self.sock.makefile(mode, buffering=0)
        return io.BufferedReader(_DeadlineReader(raw, self.sock, self.deadline))

    def sendall(self, data):
        self.sock.settimeout(_remaining_time(self.deadline))
        self.sock.sendall(data)

    def close(self):
        self.sock.close()


def _download_video(url: str, video_path: Path, timeout_seconds: float) -> None:
    _require_allowed_url(url)
    scheme, host, port = _origin(url)
    parsed = urlsplit(url)
    target = parsed.path or "/"
    if parsed.query:
        target += "?" + parsed.query
    deadline = time.monotonic() + timeout_seconds
    connection_type = _HTTPSConnection if scheme == "https" else _HTTPConnection
    # http.client does not read proxy/.netrc settings or follow redirects.
    # HTTPSConnection's default SSL context verifies certificates and hostname.
    connection = connection_type(host, port, timeout=min(timeout_seconds, 10))
    try:
        connection.connect()
        connection.sock = _DeadlineSocket(connection.sock, deadline)
        connection.request("GET", target, headers={"Accept-Encoding": "identity"})
        with connection.getresponse() as response:
            if response.status in {404, 410}:
                raise VideoInputNotFoundError(
                    "Pyramidal video was not found or is no longer available"
                )
            if not 200 <= response.status < 300:
                raise ValueError(
                    "Pyramidal video download did not return a successful response"
                )
            if (
                response.getheader("Content-Encoding", "identity").lower().strip()
                != "identity"
            ):
                raise ValueError(
                    "Compressed pyramidal video downloads are not supported"
                )
            content_length = response.getheader("Content-Length")
            expected_size = None
            if content_length is not None:
                try:
                    expected_size = int(content_length)
                except ValueError:
                    raise ValueError("Invalid pyramidal video download size") from None
                if not 0 < expected_size <= MAX_VIDEO_BYTES:
                    raise ValueError(
                        "Pyramidal video exceeds the download size limit or is empty"
                    )
            size = 0
            with video_path.open("xb") as output:
                while True:
                    _remaining_time(deadline)
                    chunk = response.read1(_DOWNLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > MAX_VIDEO_BYTES:
                        raise ValueError(
                            "Pyramidal video exceeds the download size limit"
                        )
                    output.write(chunk)
            if not size:
                raise ValueError("Pyramidal video download is empty")
            if expected_size is not None and size != expected_size:
                raise ValueError("Pyramidal video download is incomplete")
    except TimeoutError:
        raise ValueError("Pyramidal video download timed out") from None
    except (OSError, http.client.HTTPException):
        # Connection errors can contain request details. Never retain provider
        # exception text or its chain in indexing worker logs.
        raise ValueError("Pyramidal video download failed") from None
    finally:
        connection.close()


def materialize_video_input(
    content: str,
    tmp_dir: Path,
    timeout_seconds: float = 300,
) -> str:
    """Return a local video path for a trusted-origin URL or strict base64 data.

    Callers must also limit ffmpeg/ffprobe input protocols to ``file`` and
    supported video demuxers, so an uploaded playlist cannot fetch other media.
    Temporary-directory ownership and lifetime belong to the caller.
    """
    if not isinstance(content, str):
        raise ValueError("Pyramidal video input must be a URL or video data URI")
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("Pyramidal video download timeout must be finite and positive")
    video_path = tmp_dir / "source.video"
    data = _VIDEO_DATA_RE.fullmatch(content)
    try:
        if data and data.group("encoding") == "base64":
            encoded = data.group("value")
            if len(encoded) > 4 * ((MAX_VIDEO_BYTES + 2) // 3):
                raise ValueError("Pyramidal video exceeds the download size limit")
            try:
                decoded = base64.b64decode(encoded, validate=True)
            except (binascii.Error, ValueError):
                raise ValueError("Invalid base64 pyramidal video input") from None
            if not decoded or len(decoded) > MAX_VIDEO_BYTES:
                raise ValueError(
                    "Pyramidal video exceeds the download size limit or is empty"
                )
            with video_path.open("xb") as output:
                output.write(decoded)
        else:
            url = data.group("value") if data else content
            _download_video(url, video_path, timeout_seconds)
    except Exception:
        video_path.unlink(missing_ok=True)
        raise
    return video_path.as_posix()
