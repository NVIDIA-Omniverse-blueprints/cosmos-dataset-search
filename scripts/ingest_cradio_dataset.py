#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ingest an image dataset into C-Radio collections (simple and/or pyramid).

This is the cluster-side companion to the local smoke tests. It targets a
running visual-search API (in the EKS deployment or local docker compose),
uploads images to S3 with presigned URLs, creates the right collection
schemas, and ingests via ``POST /v1/collections/{id}/documents``.

The visual-search image MUST be at least the build that contains the C-Radio
embedder shape-bucketing. Earlier builds will
fail on mixed-resolution batches with ``IMAGE_SIZE_MISMATCH``.

The simple pipeline produces 1 embedding per image, so it is fast and cheap.
The pyramid pipeline produces 35 embeddings per image with the default
``[[1,1],[3,3],[5,5]]`` config, so its cost is ~35x. The script defaults to
running both pipelines but limiting pyramid to a smaller subset.

Typical usage (deployed cluster, ingress hostname):

    python scripts/ingest_cradio_dataset.py \
      --api-endpoint https://$VS_API/api \
      --image-source image_search_benchmark \
      --data-dir /data/image_search_benchmark_dataset \
      --bucket $S3_BUCKET_NAME \
      --pipelines simple,pyramid \
      --pyramid-limit 5000

Local docker compose (LocalStack):

    python scripts/ingest_cradio_dataset.py \
      --api-endpoint http://localhost:8888 \
      --image-source flickr30k \
      --bucket cradio-ingest \
      --s3-upload-endpoint http://localhost:4566 \
      --s3-presign-endpoint http://localstack:4566 \
      --pipelines simple,pyramid \
      --pyramid-limit 100

The script writes the resulting collection ids to ``--state-file`` so that
subsequent runs (or a follow-up search benchmark) can pick them up.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from importlib import import_module
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import requests
from PIL import Image


SIMPLE_PIPELINE = "cradio_simple_v4_image_search_milvus"
PYRAMID_PIPELINE = "cradio_pyramid_v4_image_search_milvus"
PIPELINE_ALIASES = {
    "simple": SIMPLE_PIPELINE,
    "pyramid": PYRAMID_PIPELINE,
    SIMPLE_PIPELINE: SIMPLE_PIPELINE,
    PYRAMID_PIPELINE: PYRAMID_PIPELINE,
}

DEFAULT_INGRESS_VERIFY_SSL = True


@dataclass
class IngestResult:
    pipeline: str
    collection_id: str
    collection_name: str
    images_uploaded: int
    documents_ingested: int
    flush_seconds: float
    ingest_seconds: float
    indexed_count: Optional[int] = None
    failures: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# HTTP helpers                                                                 #
# --------------------------------------------------------------------------- #

def _api_session(verify_ssl: bool) -> requests.Session:
    sess = requests.Session()
    sess.verify = verify_ssl
    return sess


def request_json(
    session: requests.Session,
    method: str,
    url: str,
    *,
    accept_404: bool = False,
    **kwargs: Any,
) -> Any:
    response = session.request(method, url, **kwargs)
    if accept_404 and response.status_code == 404:
        return None
    try:
        response.raise_for_status()
    except Exception:
        print(f"Request failed: {method} {url}", file=sys.stderr)
        print(response.text[:2000], file=sys.stderr)
        raise
    if not response.content:
        return None
    try:
        return response.json()
    except ValueError:
        return response.text


# --------------------------------------------------------------------------- #
# Image enumeration                                                            #
# --------------------------------------------------------------------------- #

@dataclass
class SourceImage:
    """One physical image ready for upload, with optional caption metadata."""

    source_id: str
    filename: str
    bytes_supplier: Callable[[], bytes]
    width: int
    height: int
    mime_type: str = "image/jpeg"
    captions: list[str] = field(default_factory=list)
    extra_meta: dict[str, Any] = field(default_factory=dict)


def _read_dimensions(data: bytes) -> tuple[int, int, str]:
    with Image.open(io.BytesIO(data)) as img:
        mime = f"image/{(img.format or 'jpeg').lower()}"
        return int(img.width), int(img.height), mime


def _resize_image_bytes(data: bytes, target: tuple[int, int]) -> tuple[bytes, int, int, str]:
    """Center-crop/resize ``data`` to exactly ``target`` (W, H) as JPEG."""
    from PIL import ImageOps  # local import keeps base import cost low

    with Image.open(io.BytesIO(data)) as img:
        img = img.convert("RGB")
        resized = ImageOps.fit(img, target, method=Image.Resampling.LANCZOS)
        out = io.BytesIO()
        resized.save(out, format="JPEG", quality=92)
        return out.getvalue(), int(resized.width), int(resized.height), "image/jpeg"


def iter_directory_images(
    data_dir: Path,
    *,
    extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp"),
    limit: Optional[int] = None,
    recursive: bool = True,
    resize_to: Optional[tuple[int, int]] = None,
) -> Iterable[SourceImage]:
    pattern = "**/*" if recursive else "*"
    count = 0
    for path in sorted(data_dir.glob(pattern)):
        if not path.is_file():
            continue
        if path.suffix.lower() not in extensions:
            continue

        if resize_to is not None:
            target = resize_to

            def _supplier(p: Path = path, t: tuple[int, int] = target) -> bytes:
                return _resize_image_bytes(p.read_bytes(), t)[0]

            width, height, mime = target[0], target[1], "image/jpeg"
            filename = f"{path.stem}_{target[0]}x{target[1]}.jpg"
        else:
            def _supplier(p: Path = path) -> bytes:
                return p.read_bytes()

            data = _supplier()
            try:
                width, height, mime = _read_dimensions(data)
            except Exception as exc:  # noqa: BLE001
                print(f"  skipping {path}: cannot read image header ({exc})", file=sys.stderr)
                continue
            filename = path.name

        yield SourceImage(
            source_id=path.stem,
            filename=filename,
            bytes_supplier=_supplier,
            width=width,
            height=height,
            mime_type=mime,
            extra_meta={"relative_path": str(path.relative_to(data_dir))},
        )
        count += 1
        if limit and count >= limit:
            break


def iter_flickr30k_images(limit: Optional[int]) -> Iterable[SourceImage]:
    """Yield Flickr30k Karpathy 1K images for ingestion."""
    dataset_cls = import_module(
        "src.visual_search.scripts.ingest_flickr30k_karpathy"
    ).Flickr30kDataset
    max_images = limit or 1000
    dataset = dataset_cls(max_images=max_images)
    for idx, image_id in enumerate(dataset.image_ids[:max_images]):
        pil_image = dataset.images[image_id].convert("RGB")
        flickr_id = dataset.flickr_ids.get(image_id, image_id)
        captions = list(dataset.captions.get(image_id) or [])

        def _supplier(img=pil_image) -> bytes:
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=92)
            return buffer.getvalue()

        yield SourceImage(
            source_id=f"flickr30k-{flickr_id}",
            filename=f"flickr30k_{flickr_id}.jpg",
            bytes_supplier=_supplier,
            width=int(pil_image.width),
            height=int(pil_image.height),
            mime_type="image/jpeg",
            captions=captions,
            extra_meta={"dataset": "flickr30k_karpathy_1k", "flickr_id": flickr_id},
        )


def _parse_resize(value: Optional[str]) -> Optional[tuple[int, int]]:
    if not value:
        return None
    normalized = value.lower().replace(" ", "")
    if "x" not in normalized:
        raise SystemExit(f"--resize must be WIDTHxHEIGHT, got {value!r}")
    w_s, h_s = normalized.split("x", 1)
    try:
        return int(w_s), int(h_s)
    except ValueError as exc:
        raise SystemExit(f"--resize dimensions must be integers, got {value!r}") from exc


def build_image_iterator(args: argparse.Namespace) -> Iterable[SourceImage]:
    resize_to = _parse_resize(getattr(args, "resize", None))
    if args.image_source == "flickr30k":
        if resize_to is not None:
            print(
                "  WARN: --resize is ignored for --image-source=flickr30k "
                "(Flickr30k iterator does not implement resize yet)",
                file=sys.stderr,
            )
        return iter_flickr30k_images(args.limit)
    if args.image_source in ("image_search_benchmark", "directory"):
        if not args.data_dir:
            raise SystemExit(f"--data-dir is required for --image-source={args.image_source}")
        return iter_directory_images(Path(args.data_dir), limit=args.limit, resize_to=resize_to)
    raise SystemExit(f"Unsupported --image-source={args.image_source}")


# --------------------------------------------------------------------------- #
# S3 upload                                                                    #
# --------------------------------------------------------------------------- #

def _boto3_client(endpoint_url: Optional[str]):
    """Build an S3 client that always signs with SigV4.

    AWS regions launched after January 2014 (e.g. us-east-2, eu-central-1) only
    accept SigV4 presigned URLs. boto3's auto-selected signer can fall back to
    SigV2 for certain combinations of access-key style and endpoint, which
    produces presigned URLs that the visual-search pod cannot fetch (S3 returns
    400 Bad Request). Forcing ``signature_version="s3v4"`` everywhere keeps the
    behaviour consistent across LocalStack and real AWS.
    """
    boto3 = import_module("boto3")
    config_cls = import_module("botocore.config").Config
    if endpoint_url:
        return boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID", "test"),
            aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY", "test"),
            aws_session_token=os.environ.get("AWS_SESSION_TOKEN"),
            region_name=os.environ.get("AWS_REGION", "us-east-1"),
            config=config_cls(signature_version="s3v4", s3={"addressing_style": "path"}),
        )
    region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
    return boto3.client(
        "s3",
        region_name=region,
        config=config_cls(signature_version="s3v4"),
    )


def _ensure_bucket(client, bucket: str) -> None:
    try:
        client.head_bucket(Bucket=bucket)
        return
    except Exception:
        pass
    try:
        client.create_bucket(Bucket=bucket)
    except Exception:
        # bucket may already exist and be owned elsewhere; let the upload surface the error
        pass


def upload_to_s3(
    image: SourceImage,
    bucket: str,
    key_prefix: str,
    upload_client,
    presign_client,
    presign_expires: int = 3600,
) -> str:
    key = f"{key_prefix}/{image.filename}"
    upload_client.put_object(
        Bucket=bucket,
        Key=key,
        Body=image.bytes_supplier(),
        ContentType=image.mime_type,
    )
    return presign_client.generate_presigned_url(
        "get_object",
        Params={"Bucket": bucket, "Key": key},
        ExpiresIn=presign_expires,
    )


# --------------------------------------------------------------------------- #
# Collection management                                                        #
# --------------------------------------------------------------------------- #

def _index_config() -> dict[str, Any]:
    return {
        "index_type": "GPU_CAGRA",
        "params": {
            "intermediate_graph_degree": 64,
            "graph_degree": 32,
            "build_algo": "IVF_PQ",
            "cache_dataset_on_device": "true",
            "adapt_for_cpu": "true",
        },
        "metric_type": "IP",
    }


def _collection_payload(
    pipeline: str,
    name: str,
    tags: dict[str, str],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "pipeline": pipeline,
        "name": name,
        "collection_config": {"properties": {"mmap.enabled": True}},
        "index_config": _index_config(),
        "tags": dict(tags),
    }
    if pipeline == PYRAMID_PIPELINE:
        payload["metadata_config"] = {
            "allow_dynamic_schema": True,
            "fields": [
                {"name": "image_id", "dtype": "VARCHAR", "max_length": 64},
                {"name": "source_id", "dtype": "VARCHAR", "max_length": 255},
                {"name": "source_url", "dtype": "VARCHAR", "max_length": 2048},
                {"name": "pyramid_level", "dtype": "INT64"},
                {"name": "patch_row", "dtype": "INT64"},
                {"name": "patch_col", "dtype": "INT64"},
                {"name": "patch_index", "dtype": "INT64"},
                {"name": "total_patches", "dtype": "INT64"},
            ],
        }
    return payload


def create_or_reuse_collection(
    session: requests.Session,
    api_endpoint: str,
    pipeline: str,
    name: str,
    tags: dict[str, str],
    *,
    reuse: bool = False,
) -> str:
    if reuse:
        existing = request_json(
            session, "GET", f"{api_endpoint}/v1/collections?name={name}", accept_404=True,
        ) or {}
        entries = existing.get("collections") or existing.get("items") or existing.get("data") or []
        if isinstance(entries, dict):
            entries = [entries]
        for entry in entries:
            entry_name = entry.get("name") or entry.get("collection", {}).get("name")
            if entry_name == name:
                cid = entry.get("id") or entry.get("collection", {}).get("id")
                if cid:
                    print(f"  reusing existing collection {name} (id={cid})")
                    return cid

    payload = _collection_payload(pipeline, name, tags)
    data = request_json(session, "POST", f"{api_endpoint}/v1/collections", json=payload, timeout=120)
    collection = data.get("collection", data)
    return collection["id"]


# --------------------------------------------------------------------------- #
# Document ingestion                                                           #
# --------------------------------------------------------------------------- #

def _document_payload(
    image: SourceImage,
    url: str,
    pipeline: str,
    collection_tag: str,
) -> dict[str, Any]:
    # The visual-search DocumentUploadBase.metadata field is a flat
    # dict[str, str | int | float | bool] with each string capped at 1024 chars
    # and a max of 42 entries. Stringify everything else and only keep the most
    # useful caption to stay well under the limit.
    meta: dict[str, Any] = {
        "filename": image.filename,
        "ingest_tag": collection_tag,
        "pipeline": pipeline,
        # IMPORTANT: ``image_width`` and ``image_height`` let the visual-search
        # CRadioSimpleDocumentEmbedder bucket batches by predicted shape WITHOUT
        # re-decoding the image bytes — required for efficient mixed-resolution
        # ingest after the shape-bucketing fix.
        "image_width": int(image.width),
        "image_height": int(image.height),
    }
    if image.captions:
        first = image.captions[0]
        if isinstance(first, str):
            meta["caption"] = first[:1024]
    for key, value in image.extra_meta.items():
        if isinstance(value, (str, int, float, bool)):
            if isinstance(value, str):
                value = value[:1024]
            meta[key] = value
        else:
            meta[key] = str(value)[:1024]
    return {
        "id": image.source_id,
        "url": url,
        "mime_type": image.mime_type,
        "metadata": meta,
    }


def ingest_documents(
    session: requests.Session,
    api_endpoint: str,
    collection_id: str,
    documents: list[dict[str, Any]],
    *,
    batch_size: int,
    timeout: int,
    existence_check_mode: str = "skip",
) -> tuple[int, list[str]]:
    sent = 0
    failures: list[str] = []
    for start in range(0, len(documents), batch_size):
        batch = documents[start : start + batch_size]
        try:
            request_json(
                session,
                "POST",
                f"{api_endpoint}/v1/collections/{collection_id}/documents"
                f"?existence_check_mode={existence_check_mode}",
                json=batch,
                timeout=timeout,
            )
            sent += len(batch)
        except Exception as exc:  # noqa: BLE001
            failures.append(f"batch {start}-{start + len(batch)}: {exc}")
            print(f"  ingest batch failed at offset {start}: {exc}", file=sys.stderr)
    return sent, failures


def flush_collection(
    session: requests.Session,
    api_endpoint: str,
    collection_id: str,
    timeout: int = 180,
) -> float:
    start = time.perf_counter()
    request_json(
        session,
        "POST",
        f"{api_endpoint}/v1/admin/collections/{collection_id}/flush",
        timeout=timeout,
    )
    return time.perf_counter() - start


def wait_for_collection_count(
    session: requests.Session,
    api_endpoint: str,
    collection_id: str,
    expected_min: int,
    timeout: int = 600,
    poll_seconds: float = 5.0,
) -> Optional[int]:
    deadline = time.time() + timeout
    last_count: Optional[int] = None
    while time.time() < deadline:
        data = request_json(session, "GET", f"{api_endpoint}/v1/collections/{collection_id}", timeout=30)
        last_count = int(
            data.get("total_documents_count")
            or data.get("collection", {}).get("total_documents_count")
            or 0
        )
        if last_count >= expected_min:
            return last_count
        time.sleep(poll_seconds)
    print(
        f"  WARN: timed out waiting for {expected_min} indexed docs in {collection_id}; "
        f"last_count={last_count}",
        file=sys.stderr,
    )
    return last_count


# --------------------------------------------------------------------------- #
# Pipeline orchestration                                                       #
# --------------------------------------------------------------------------- #

@contextmanager
def _progress(action: str, total: int):
    start = time.perf_counter()
    print(f"  {action}: 0/{total}", flush=True)
    yield
    elapsed = time.perf_counter() - start
    print(f"  {action}: done in {elapsed:.1f}s", flush=True)


def stage_images_to_s3(
    images: list[SourceImage],
    bucket: str,
    key_prefix: str,
    upload_client,
    presign_client,
    presign_expires: int,
) -> list[tuple[SourceImage, str]]:
    out: list[tuple[SourceImage, str]] = []
    total = len(images)
    last_log = 0
    print(f"  uploading {total} images to s3://{bucket}/{key_prefix}/")
    for idx, image in enumerate(images, start=1):
        url = upload_to_s3(
            image,
            bucket=bucket,
            key_prefix=key_prefix,
            upload_client=upload_client,
            presign_client=presign_client,
            presign_expires=presign_expires,
        )
        out.append((image, url))
        if idx % 200 == 0 or idx == total or idx - last_log >= 200:
            last_log = idx
            print(f"    uploaded {idx}/{total}", flush=True)
    return out


def ingest_pipeline(
    session: requests.Session,
    api_endpoint: str,
    pipeline: str,
    images_with_urls: list[tuple[SourceImage, str]],
    *,
    collection_name: str,
    storage_secrets_tag: Optional[str],
    storage_template: Optional[str],
    batch_size: int,
    timeout: int,
    reuse: bool,
    wait_for_index: bool,
    expected_docs_per_image: int,
) -> IngestResult:
    tags: dict[str, str] = {
        "dataset": "cradio-ingest",
        "embedding_type": "cradio_pyramid" if pipeline == PYRAMID_PIPELINE else "cradio_simple",
    }
    if storage_secrets_tag:
        tags["storage-secrets"] = storage_secrets_tag
    if storage_template:
        tags["storage-template"] = storage_template

    print(f"\n[{pipeline}] creating/reusing collection {collection_name}")
    collection_id = create_or_reuse_collection(
        session, api_endpoint, pipeline, collection_name, tags, reuse=reuse,
    )
    print(f"  collection_id={collection_id}")

    docs = [
        _document_payload(image, url, pipeline=pipeline, collection_tag=collection_name)
        for image, url in images_with_urls
    ]

    ingest_start = time.perf_counter()
    print(f"[{pipeline}] ingesting {len(docs)} documents in batches of {batch_size}")
    sent, failures = ingest_documents(
        session,
        api_endpoint,
        collection_id,
        docs,
        batch_size=batch_size,
        timeout=timeout,
    )
    ingest_seconds = time.perf_counter() - ingest_start

    print(f"[{pipeline}] flushing collection {collection_id}")
    flush_seconds = flush_collection(session, api_endpoint, collection_id)

    indexed_count: Optional[int] = None
    if wait_for_index:
        expected_min = sent * expected_docs_per_image
        print(
            f"[{pipeline}] waiting for indexer to reach at least {expected_min} docs "
            f"(=={sent} images × {expected_docs_per_image})"
        )
        indexed_count = wait_for_collection_count(
            session, api_endpoint, collection_id, expected_min=expected_min,
        )

    return IngestResult(
        pipeline=pipeline,
        collection_id=collection_id,
        collection_name=collection_name,
        images_uploaded=len(images_with_urls),
        documents_ingested=sent,
        flush_seconds=flush_seconds,
        ingest_seconds=ingest_seconds,
        indexed_count=indexed_count,
        failures=failures,
    )


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #

def parse_pipelines(value: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in value.split(","):
        key = item.strip()
        if not key:
            continue
        if key not in PIPELINE_ALIASES:
            raise argparse.ArgumentTypeError(f"Unknown pipeline {key!r}")
        full = PIPELINE_ALIASES[key]
        if full not in seen:
            out.append(full)
            seen.add(full)
    if not out:
        raise argparse.ArgumentTypeError("At least one pipeline is required")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ingest an image dataset into C-Radio collections (simple and/or pyramid).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--api-endpoint", required=True,
                        help="Visual-search API endpoint, e.g. https://<ingress>/api or http://localhost:8888")
    parser.add_argument("--no-verify-ssl", action="store_true",
                        help="Skip TLS verification (e.g. self-signed ingress)")
    parser.add_argument("--image-source", choices=["flickr30k", "image_search_benchmark", "directory"],
                        default="flickr30k")
    parser.add_argument("--data-dir", help="Filesystem directory of images for image_search_benchmark/directory")
    parser.add_argument("--limit", type=int, default=None,
                        help="Maximum images for the SIMPLE pipeline (and shared upload pool)")
    parser.add_argument("--resize", default=None,
                        help="Resize every image to WIDTHxHEIGHT before upload, e.g. 512x512. "
                             "Ignored for --image-source=flickr30k. Used to build the fixed-"
                             "resolution C-Radio collections side by side with native ones.")
    parser.add_argument("--pyramid-limit", type=int, default=5000,
                        help="Maximum images to send to the PYRAMID pipeline (35x cost vs simple)")
    parser.add_argument("--pipelines", type=parse_pipelines, default=parse_pipelines("simple,pyramid"))
    parser.add_argument("--collection-prefix", default="cradio-ingest",
                        help="Prefix for the auto-generated collection names")
    parser.add_argument("--simple-collection-name",
                        help="Override the simple-pipeline collection name (default: <prefix>-simple-<8hex>)")
    parser.add_argument("--pyramid-collection-name",
                        help="Override the pyramid-pipeline collection name (default: <prefix>-pyramid-<8hex>)")
    parser.add_argument("--reuse-collections", action="store_true",
                        help="Look up existing collection by name and reuse instead of creating new")
    parser.add_argument("--bucket", required=True, help="S3 bucket name for staged uploads")
    parser.add_argument("--s3-key-prefix", default="cradio-ingest",
                        help="Object-key prefix; a per-run uuid suffix is appended")
    parser.add_argument("--s3-upload-endpoint", default=None,
                        help="S3 endpoint URL for uploads (e.g. http://localhost:4566 for LocalStack)")
    parser.add_argument("--s3-presign-endpoint", default=None,
                        help="S3 endpoint URL used to sign URLs the visual-search pod will fetch "
                             "(e.g. http://localstack:4566 from inside docker)")
    parser.add_argument("--presign-expires", type=int, default=3600)
    parser.add_argument("--storage-secrets-tag",
                        help="``storage-secrets`` tag attached to the collection. Defaults to "
                             "``local-env`` for LocalStack and to ``$S3_BUCKET_NAME-secrets-videos`` "
                             "in cluster setups; pass explicitly to override.")
    parser.add_argument("--storage-template",
                        help="Optional ``storage-template`` tag, e.g. "
                             "``s3://my-bucket/cradio-ingest/{{filename}}``")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Documents per ingestion POST. Keep small for pyramid because of NIM batch limits.")
    parser.add_argument("--ingest-timeout", type=int, default=1800)
    parser.add_argument("--wait-for-index", action="store_true",
                        help="Poll the collection until total_documents_count matches the expected count")
    parser.add_argument("--state-file", type=Path,
                        help="Write a JSON summary with collection ids here (consumed by follow-up benchmarks)")
    args = parser.parse_args()

    api_endpoint = args.api_endpoint.rstrip("/")
    verify_ssl = not args.no_verify_ssl
    session = _api_session(verify_ssl)

    print(f"Pinging visual-search at {api_endpoint}/health")
    health = session.get(f"{api_endpoint}/health", timeout=15)
    health.raise_for_status()

    # Resolve S3 clients and bucket
    upload_client = _boto3_client(args.s3_upload_endpoint)
    presign_client = (
        _boto3_client(args.s3_presign_endpoint)
        if args.s3_presign_endpoint and args.s3_presign_endpoint != args.s3_upload_endpoint
        else upload_client
    )
    _ensure_bucket(upload_client, args.bucket)

    # Pick a per-run key prefix so reruns don't collide
    run_id = uuid.uuid4().hex[:8]
    run_key_prefix = f"{args.s3_key_prefix}/{run_id}"

    print(f"Reading images from source={args.image_source}, limit={args.limit}")
    images: list[SourceImage] = []
    for image in build_image_iterator(args):
        images.append(image)
        if args.limit and len(images) >= args.limit:
            break
    if not images:
        print("ERROR: no images discovered", file=sys.stderr)
        return 2
    print(f"Discovered {len(images)} images for upload")

    # Upload once; both pipelines reuse the same presigned URLs.
    images_with_urls = stage_images_to_s3(
        images,
        bucket=args.bucket,
        key_prefix=run_key_prefix,
        upload_client=upload_client,
        presign_client=presign_client,
        presign_expires=args.presign_expires,
    )

    # Defaults for storage-secrets: local-env when targeting LocalStack, else
    # the conventional in-cluster secret name keyed on bucket.
    default_storage_secret = (
        "local-env" if (args.s3_upload_endpoint and "localhost" in args.s3_upload_endpoint
                        or args.s3_upload_endpoint and "localstack" in args.s3_upload_endpoint)
        else f"{args.bucket}-secrets-videos"
    )
    storage_secrets_tag = args.storage_secrets_tag or default_storage_secret

    results: list[IngestResult] = []

    if SIMPLE_PIPELINE in args.pipelines:
        simple_subset = images_with_urls
        simple_name = (
            args.simple_collection_name
            or f"{args.collection_prefix}-simple-{run_id}"
        )
        result = ingest_pipeline(
            session,
            api_endpoint,
            pipeline=SIMPLE_PIPELINE,
            images_with_urls=simple_subset,
            collection_name=simple_name,
            storage_secrets_tag=storage_secrets_tag,
            storage_template=args.storage_template,
            batch_size=args.batch_size,
            timeout=args.ingest_timeout,
            reuse=args.reuse_collections,
            wait_for_index=args.wait_for_index,
            expected_docs_per_image=1,
        )
        results.append(result)

    if PYRAMID_PIPELINE in args.pipelines:
        # Pyramid produces 35x docs, so default to a smaller slice.
        pyramid_subset = (
            images_with_urls[: args.pyramid_limit] if args.pyramid_limit else images_with_urls
        )
        pyramid_name = (
            args.pyramid_collection_name
            or f"{args.collection_prefix}-pyramid-{run_id}"
        )
        print(
            f"\n[pyramid] ingesting subset of {len(pyramid_subset)}/{len(images_with_urls)} images "
            f"(35 embeddings each)"
        )
        result = ingest_pipeline(
            session,
            api_endpoint,
            pipeline=PYRAMID_PIPELINE,
            images_with_urls=pyramid_subset,
            collection_name=pyramid_name,
            storage_secrets_tag=storage_secrets_tag,
            storage_template=args.storage_template,
            batch_size=max(1, args.batch_size // 4),  # pyramid is heavier
            timeout=args.ingest_timeout,
            reuse=args.reuse_collections,
            wait_for_index=args.wait_for_index,
            expected_docs_per_image=35,
        )
        results.append(result)

    print("\n========== Ingestion summary ==========")
    for result in results:
        print(
            f"{result.pipeline:>40}  collection_id={result.collection_id}  "
            f"images={result.images_uploaded}  docs={result.documents_ingested}  "
            f"indexed={result.indexed_count}  "
            f"ingest_s={result.ingest_seconds:.1f}  flush_s={result.flush_seconds:.1f}  "
            f"failures={len(result.failures)}"
        )
    if args.state_file:
        args.state_file.parent.mkdir(parents=True, exist_ok=True)
        args.state_file.write_text(
            json.dumps(
                {
                    "api_endpoint": api_endpoint,
                    "bucket": args.bucket,
                    "key_prefix": run_key_prefix,
                    "run_id": run_id,
                    "results": [asdict(r) for r in results],
                },
                indent=2,
            )
        )
        print(f"State written to {args.state_file}")

    return 0 if all(not r.failures for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
