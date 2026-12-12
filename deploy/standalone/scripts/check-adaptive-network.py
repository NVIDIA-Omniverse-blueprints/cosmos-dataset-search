# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only dependency probes from the application's network namespace.

No inference, writes, retries, redirects, response bodies or credentials in output.
TCP success does not establish database authentication or collection readiness.
"""

import argparse
import json
import os
import socket
import urllib.parse
import urllib.request
from pathlib import Path


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        """Refuse redirects so credentials cannot be forwarded to another endpoint."""
        return None


def http_probe(url, key="", model=None):
    """Check bounded HTTP access and optionally the exact advertised model ID."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Invalid endpoint")
    if parsed.username or parsed.password:
        raise ValueError("Credentials must not be embedded in endpoints")
    headers = {"Authorization": "Bearer " + key} if key else {}
    opener = urllib.request.build_opener(NoRedirect())
    with opener.open(
        urllib.request.Request(url, headers=headers), timeout=10
    ) as response:
        if response.status != 200:
            raise ValueError("Unexpected HTTP status")
        if model is not None:
            value = json.loads(response.read(1024 * 1024))
            if not model or model not in {item.get("id") for item in value["data"]}:
                raise ValueError("Configured model is absent")
        else:
            # Read at most one byte: this is a connectivity/access check only.
            response.read(1)


def tcp_probe(value, default_port):
    """Check TCP reachability without submitting work to the dependency."""
    if not value:
        raise ValueError("Missing endpoint")
    parsed = urllib.parse.urlsplit(value if "://" in value else "//" + value)
    if not parsed.hostname:
        raise ValueError("Missing hostname")
    with socket.create_connection(
        (parsed.hostname, parsed.port or default_port), timeout=10
    ):
        pass


def lance_probe():
    """Check existing local storage access without creating or changing files."""
    value = os.getenv("LANCEDB_URI", "").strip()
    path = Path(value)
    if not value or "://" in value or not path.is_absolute() or not path.is_dir():
        raise ValueError("LANCEDB_URI must name an existing absolute local directory")
    if not os.access(path, os.R_OK | os.W_OK | os.X_OK):
        raise PermissionError("LanceDB directory is not accessible to this process")


def check(dependencies_only=False, media_url_file=None):
    """Probe configured dependencies and return only sanitized status information."""
    rows = []

    def probe(name, scope, callback):
        """Record success or a sanitized exception type for one dependency."""
        try:
            callback()
            rows.append({"dependency": name, "scope": scope, "passed": True})
        except Exception as exc:
            # URLs may contain signed credentials; never include exception text.
            rows.append(
                {
                    "dependency": name,
                    "scope": scope,
                    "passed": False,
                    "error_type": type(exc).__name__,
                }
            )

    backend = os.getenv("VECTOR_DB_BACKEND", "milvus").strip().lower()
    if backend == "lancedb":
        probe("LANCEDB_URI", "local directory access only", lance_probe)
    elif backend == "milvus":
        probe(
            "MILVUS_DOCUMENT_STORE_URI",
            "TCP connectivity only",
            lambda: tcp_probe(os.getenv("MILVUS_DOCUMENT_STORE_URI", ""), 19530),
        )
    else:
        rows.append(
            {
                "dependency": "VECTOR_DB_BACKEND",
                "scope": "backend selection",
                "passed": False,
                "error_type": "ValueError",
            }
        )
    for name, port in (
        ("COSMOS_EMBED_NIM_URI", 8000),
        ("CAPTION_PG_URL", 5432),
    ):
        probe(
            name, "TCP connectivity only", lambda: tcp_probe(os.getenv(name, ""), port)
        )
    probe(
        "REFINEMENT_DB_URL",
        "job-store TCP connectivity only",
        lambda: tcp_probe(
            os.getenv("REFINEMENT_DB_URL", os.getenv("ANNOTATIONS_DB_URL", "")), 5432
        ),
    )
    if (
        os.getenv("CAPTION_EMBED_PROVIDER", "").strip().lower() or "nemotron3"
    ) == "nemotron3":
        probe(
            "CAPTION_EMBED_NIM_URL",
            "Nemotron OSS HTTP health only",
            lambda: http_probe(
                os.environ["CAPTION_EMBED_NIM_URL"].rstrip("/")
                + os.getenv("CAPTION_EMBED_HEALTH_PATH", "/health"),
                os.getenv("CAPTION_EMBED_NIM_API_KEY", ""),
            ),
        )
    if not dependencies_only:
        for role in (
            "REFINEMENT_PLANNER",
            "REFINEMENT_VLM",
            "REFINEMENT_JUDGE",
            "ADAPTIVE_JUDGE",
        ):
            probe(
                role,
                "HTTP access and exact model ID",
                lambda: http_probe(
                    os.environ[role + "_BASE_URL"].rstrip("/") + "/models",
                    os.environ[role + "_API_KEY"],
                    os.environ[role + "_MODEL"],
                ),
            )
        probe(
            "ADAPTIVE_T2V_BASE_URL",
            "generator HTTP health only",
            lambda: http_probe(
                os.environ["ADAPTIVE_T2V_BASE_URL"].rstrip("/") + "/health",
                os.getenv("ADAPTIVE_T2V_API_KEY", ""),
            ),
        )
    if media_url_file:
        probe(
            "media-object",
            "HTTP access to one object",
            lambda: http_probe(Path(media_url_file).read_text().strip()),
        )
    return {
        "passed": all(row["passed"] for row in rows),
        "dependencies_only": dependencies_only,
        "media_checked": bool(media_url_file),
        "checks": rows,
    }


def main():
    """Run the selected read-only checks and emit a bounded JSON receipt."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dependencies-only",
        action="store_true",
        help="Probe vector storage and metadata access only; skip models",
    )
    parser.add_argument(
        "--media-url-file",
        type=Path,
        help="Private file with a short-lived signed URL for one sample object",
    )
    args = parser.parse_args()
    receipt = check(args.dependencies_only, args.media_url_file)
    print(json.dumps(receipt, indent=2))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
