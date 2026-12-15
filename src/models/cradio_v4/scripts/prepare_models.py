# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare pinned C-RADIO artifacts for an offline service image."""

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath

CHUNK_SIZE = 1024 * 1024


def is_hugging_face_origin(url: str) -> bool:
    """Only the canonical HTTPS origin may receive the optional HF token."""
    try:
        parts = urllib.parse.urlsplit(url)
        return (
            parts.scheme == "https"
            and parts.hostname == "huggingface.co"
            and parts.port in (None, 443)
            and parts.username is None
            and parts.password is None
        )
    except ValueError:
        return False


class HuggingFaceRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Keep authenticated download chains on HTTPS without forwarding secrets."""

    # Python 3.10 has no 308 dispatch. Reuse urllib's redirect/loop processing.
    http_error_308 = urllib.request.HTTPRedirectHandler.http_error_302

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlsplit(newurl).scheme != "https":
            raise urllib.error.URLError(
                "Authenticated downloads require HTTPS redirects"
            )
        # For our GET downloads, permanent 308 and temporary 307 redirects have
        # the same method semantics; Python 3.10 only recognizes the latter.
        redirect_code = 307 if code == 308 else code
        redirected = super().redirect_request(
            req, fp, redirect_code, msg, headers, newurl
        )
        if redirected is not None:
            redirected.remove_header("Authorization")
            if is_hugging_face_origin(req.full_url) and is_hugging_face_origin(newurl):
                authorization = req.get_header("Authorization")
                if authorization:
                    redirected.add_unredirected_header("Authorization", authorization)
        return redirected


@contextlib.contextmanager
def artifact_response(url: str):
    token = (
        os.environ.get("HF_TOKEN", "").strip() if is_hugging_face_origin(url) else ""
    )
    try:
        request = urllib.request.Request(
            url, headers={"User-Agent": "cradio-model-preparation/1"}
        )
        open_request = urllib.request.urlopen
        if token:
            request.add_unredirected_header("Authorization", f"Bearer {token}")
            open_request = urllib.request.build_opener(
                HuggingFaceRedirectHandler()
            ).open
        with open_request(request, timeout=120) as response:
            yield response
    except Exception as error:
        if not token:
            raise
        # Servers, redirects, and malformed header errors can echo credentials.
        # Preserve only an HTTP status, never remote messages or chained errors.
        status = ""
        if isinstance(error, urllib.error.HTTPError) and isinstance(error.code, int):
            status = f" (HTTP {error.code})"
        raise urllib.error.URLError(
            f"Authenticated Hugging Face download failed{status}"
        ) from None


def checked_path(root: Path, relative: str) -> Path:
    """Reject absolute paths, traversal and symlink escapes from artifact paths."""
    parts = PurePosixPath(relative)
    if not relative or parts.is_absolute() or ".." in parts.parts:
        raise ValueError(f"Unsafe artifact path: {relative}")
    root = root.resolve()
    path = root.joinpath(*parts.parts)
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"Artifact path escapes output directory: {relative}")
    return path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_artifact(path: Path, record: dict) -> None:
    """Verify both size and digest, including artifacts supplied by a build cache."""
    if not path.is_file():
        raise ValueError(f"Missing artifact: {path}")
    if path.stat().st_size != record["size"]:
        raise ValueError(f"Artifact size mismatch: {path}")
    if file_sha256(path) != record["sha256"]:
        raise ValueError(f"Artifact SHA256 mismatch: {path}")


def fetch_artifact(root: Path, record: dict, verify_only: bool = False) -> Path:
    destination = checked_path(root, record["path"])
    if destination.exists() or verify_only:
        verify_artifact(destination, record)
        return destination
    if not record["url"].startswith("https://"):
        raise ValueError("Model downloads require HTTPS")
    destination.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        temporary = None
        try:
            with artifact_response(record["url"]) as response:
                with tempfile.NamedTemporaryFile(
                    dir=destination.parent, prefix=".download-", delete=False
                ) as stream:
                    temporary = Path(stream.name)
                    downloaded = 0
                    while chunk := response.read(CHUNK_SIZE):
                        downloaded += len(chunk)
                        if downloaded > record["size"]:
                            raise ValueError(
                                f"Download exceeds pinned size: {record['path']}"
                            )
                        stream.write(chunk)
            verify_artifact(temporary, record)
            temporary.replace(destination)
            print(f"Verified {record['path']} ({record['size']} bytes)", flush=True)
            return destination
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    raise RuntimeError("Unreachable download retry state")


def unpack_source(archive: Path, destination: Path, prefix: str, verify_only=False):
    """Replace or verify the exact pinned tree, rejecting stale files and links."""
    if destination.is_symlink():
        raise ValueError("Unexpected source directory symlink")
    with tarfile.open(archive, mode="r:gz") as source:
        members = source.getmembers()
        if sum(member.size for member in members) > 512 * 1024 * 1024:
            raise ValueError("RADIO source archive exceeds extraction size limit")
        entries = []
        expected_paths = set()
        for member in members:
            parts = PurePosixPath(member.name)
            if parts.is_absolute() or ".." in parts.parts:
                raise ValueError(f"Unsafe source archive path: {member.name}")
            if not parts.parts or parts.parts[0] != prefix:
                raise ValueError(f"Unexpected source archive prefix: {member.name}")
            if not (member.isfile() or member.isdir()):
                raise ValueError(
                    f"Source archive contains a link or device: {member.name}"
                )
            if len(parts.parts) == 1:
                continue
            relative = str(PurePosixPath(*parts.parts[1:]))
            entries.append((member, relative))
            expected_paths.add(relative)
            expected_paths.update(
                str(parent)
                for parent in PurePosixPath(relative).parents
                if str(parent) != "."
            )
        if verify_only:
            actual_paths = set()
            for path in destination.rglob("*"):
                relative = path.relative_to(destination).as_posix()
                if path.is_symlink() or not (path.is_file() or path.is_dir()):
                    raise ValueError(f"Unexpected source entry: {relative}")
                actual_paths.add(relative)
            unexpected = actual_paths - expected_paths
            if unexpected:
                raise ValueError(f"Unexpected source entries: {sorted(unexpected)}")
        else:
            if destination.exists():
                shutil.rmtree(destination)
            destination.mkdir(parents=True)
        for member, relative in entries:
            target = checked_path(destination, relative)
            if member.isdir():
                if verify_only:
                    if not target.is_dir():
                        raise ValueError(f"Source directory mismatch: {relative}")
                else:
                    target.mkdir(parents=True, exist_ok=True)
                continue
            with source.extractfile(member) as stream:
                if verify_only:
                    expected = hashlib.sha256(stream.read()).hexdigest()
                    if not target.is_file() or file_sha256(target) != expected:
                        raise ValueError(f"Source file mismatch: {relative}")
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("wb") as output:
                        shutil.copyfileobj(stream, output, CHUNK_SIZE)
                    target.chmod(0o644)


def prepare(manifest_path: Path, output: Path, verify_only: bool = False) -> dict:
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported model manifest schema")
    records = [manifest["source"], *manifest["artifacts"]]
    seen_paths = set()
    for record in records:
        checked_path(output, record["path"])
        if record["path"] in seen_paths:
            raise ValueError(f"Duplicate artifact path: {record['path']}")
        seen_paths.add(record["path"])
        if len(record["sha256"]) != 64 or any(
            c not in "0123456789abcdef" for c in record["sha256"]
        ):
            raise ValueError(f"Invalid SHA256: {record['path']}")
        if not isinstance(record["size"], int) or record["size"] <= 0:
            raise ValueError(f"Invalid artifact size: {record['path']}")
    for record in records:
        fetch_artifact(output, record, verify_only=verify_only)
    unpack_source(
        checked_path(output, manifest["source"]["path"]),
        output / "radio",
        manifest["source"]["archive_prefix"],
        verify_only=verify_only,
    )
    for snapshot in manifest["hf_snapshots"]:
        reference = checked_path(
            output,
            f"models/huggingface/hub/models--{snapshot['repo'].replace('/', '--')}/refs/main",
        )
        if verify_only:
            if not reference.is_file() or reference.read_text() != snapshot["revision"]:
                raise ValueError(
                    f"Hugging Face snapshot reference mismatch: {reference}"
                )
        else:
            reference.parent.mkdir(parents=True, exist_ok=True)
            reference.write_text(snapshot["revision"])
    receipt = {
        "schema_version": 1,
        "manifest_sha256": file_sha256(manifest_path),
        "source_commit": manifest["source"]["revision"],
        "artifacts": [
            {key: record[key] for key in ("path", "size", "sha256", "url")}
            for record in records
        ],
        "hf_snapshots": manifest["hf_snapshots"],
    }
    if not verify_only:
        receipt_path = output / "model-provenance.json"
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
        receipt_path.chmod(0o644)
        for record in records:
            checked_path(output, record["path"]).chmod(0o644)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("model-manifest.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    receipt = prepare(args.manifest, args.output, verify_only=args.verify_only)
    print(json.dumps({"verified_artifacts": len(receipt["artifacts"])}))


if __name__ == "__main__":
    main()
