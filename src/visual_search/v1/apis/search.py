# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import ast
import base64
import copy
import json
import math
import os
import re
from builtins import anext
from dataclasses import dataclass
from typing import Any, Dict, Final, List, Optional
from urllib.parse import unquote, urlparse
from weakref import WeakKeyDictionary

import boto3
import kubernetes
import requests
from botocore.client import BaseClient
from botocore.config import Config
from fastapi import APIRouter, Body, Depends, HTTPException
from kubernetes.client.rest import ApiException
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from haystack import Document as HaystackDocument
from haystack import Pipeline
from src.haystack.components.caption import (
    CaptionBM25Retriever,
    bm25_scores,
    intersect_vector_caption,
    union_ranked_documents,
)
from src.haystack.components.caption.caption_embedding_nim_client import (
    CaptionEmbeddingNIMError,
)
from src.haystack.components.caption.caption_embedding_provenance import (
    CaptionEmbeddingProvenanceError,
    CaptionEmbeddingProvenanceUnavailableError,
)
from src.haystack.components.caption.caption_semantic_retriever import (
    CaptionEmbeddingsNotFoundError,
    CaptionSemanticRetriever,
)
from src.haystack.components.filtering_models import (
    ClassifierInputError,
    LinearClassifierFilter,
)
from src.haystack.components.milvus.filter_utils import LogicalFilterClause
from src.haystack.components.score_fusion import (
    attach_semantic_text_scores,
    primary_score_rank_documents,
    rrf_rank_documents,
)
from src.haystack.components.vector_store import (
    VectorDocumentStore,
    is_vector_document_store,
)
from src.haystack.components.video.camera_advisor import CameraAdvisor
from src.haystack.components.video.camera_weighted_reranker import rerank_multicam
from src.haystack.components.video.cosmos_video_embedder import CosmosEmbedInputError
from src.visual_search.common.cradio_v4 import validate_search_query
from src.visual_search.common.exceptions import SecretsNotFoundError
from src.visual_search.common.multicamera import (
    CameraAdvice,
    MultiCameraConfig,
    camera_refinement_context,
    camera_view_timeline,
    get_multicamera_config,
    normalize_camera_metadata,
    select_camera_views,
)
from src.visual_search.common.openapi_contract import error_responses
from src.visual_search.v1.apis.nvcf_file_based_secrets_manager import (
    NVCFFileBasedSecretsManager,
)

from ...common import db_models
from ...common.apis.collections import GetCollectionModel, GetPipeline, pipeline_handler
from ...common.db_models import list_collections
from ...common.models import (
    Collection,
    MimeType,
    RadiusSearch,
    RetrievalQuery,
    RetrievedCameraView,
    RetrievedDocument,
    SearchRequest,
    SearchResponse,
)
from ...common.pipelines import EnabledPipeline, get_document_stores, run_query_pipeline
from ...common.pyramidal_search import (
    clip_identity,
    clip_identity_filter,
    clip_response_document,
    resolve_annotation_clip_ids,
)
from ...common.refinement_contract import RefinementContext
from ...common.refinement_runtime import (
    RefinementRuntimeUnavailable,
    refinement_context_ttl_seconds,
    refinement_max_candidates,
    require_supported_runner_mode,
)
from ...logger import logger
from .document_indexing import create_safe_name
from .k8s_secrets import get_k8s_secret

router = APIRouter()

_camera_advisor: Optional[CameraAdvisor] = None
_caption_semantic_retrievers: WeakKeyDictionary[
    VectorDocumentStore, CaptionSemanticRetriever
] = WeakKeyDictionary()


@dataclass(frozen=True)
class FastSearchExecution:
    """Internal fast-search output with optional context-ready candidates."""

    response: SearchResponse
    candidates: List[Dict[str, Any]]


def _has_unresolved_placeholder(value: str) -> bool:
    """Recognize placeholders even in a previously URL-encoded media reference."""

    while True:
        if "{{" in value or "}}" in value:
            return True
        decoded = unquote(value)
        if decoded == value:
            return False
        # Every changed pass consumes percent escapes and shortens the string,
        # so repeated encoding cannot cycle or require unbounded decoding.
        value = decoded


def _resolve_storage_template(
    metadata: Dict[str, Any], storage_template: Optional[str]
) -> Optional[str]:
    """Resolve every field before signing; static templates are already complete."""

    if not storage_template:
        return None
    resolved = storage_template
    for match in re.finditer(r"\{\{(\w+)\}\}", storage_template):
        value = metadata.get(match.group(1))
        if value is None or not str(value).strip():
            return None
        replacement = str(value)
        if _has_unresolved_placeholder(replacement):
            return None
        resolved = resolved.replace(match.group(0), replacement)
    return None if _has_unresolved_placeholder(resolved) else resolved


def _canonical_media_uri(
    metadata: Dict[str, Any],
    storage_template: Optional[str],
) -> Optional[str]:
    """Resolve a durable media reference without persisting signed URLs."""

    resolved = _resolve_storage_template(metadata, storage_template)
    if resolved:
        return resolved

    source_url = metadata.get("source_url")
    if (
        not isinstance(source_url, str)
        or not source_url
        or _has_unresolved_placeholder(source_url)
    ):
        return None
    if source_url.startswith("s3://"):
        return source_url
    if not source_url.startswith(("http://", "https://")):
        return source_url

    try:
        parsed = urlparse(source_url)
        hostname = parsed.hostname or ""
        path = parsed.path.lstrip("/")
        s3_host = re.fullmatch(
            r"(?:(?P<bucket>.+)\.)?s3"
            r"(?:-accelerate(?:\.dualstack)?"
            r"|(?:-fips)?(?:[.-](?:dualstack\.)?[a-z0-9-]+)?)"
            r"\.amazonaws\.com(?:\.cn)?",
            hostname,
        )
        if s3_host and s3_host.group("bucket"):
            # Preserve URI escapes until media_access decodes the object key.
            # Decoding here rejects spaces and double-decodes literal escapes.
            return f"s3://{s3_host.group('bucket')}/{path}"
        configured_endpoint = os.getenv("AWS_ENDPOINT_URL")
        endpoint = urlparse(configured_endpoint) if configured_endpoint else None
        matches_root_endpoint = bool(
            endpoint
            and hostname == endpoint.hostname
            and parsed.port == endpoint.port
            and endpoint.path in {"", "/"}
        )
        is_local_path_style = hostname == "localstack" or (
            hostname in {"localhost", "127.0.0.1"}
            and (parsed.port == 4566 or matches_root_endpoint)
        )
        if (s3_host or is_local_path_style) and "/" in path:
            bucket, key = path.split("/", 1)
            return f"s3://{bucket}/{key}"
        if not parsed.query and not parsed.fragment:
            return source_url
    except (TypeError, ValueError):
        return None
    return None


def _snapshot_candidate(
    *,
    collection_id: str,
    document: HaystackDocument,
    coarse_rank: int,
    storage_template: Optional[str],
    storage_secrets: Optional[str],
    generate_asset_url: bool,
    camera_config: Optional[MultiCameraConfig] = None,
    camera_advice: Optional[CameraAdvice] = None,
    camera_documents: Optional[List[HaystackDocument]] = None,
    camera_storage: Optional[Dict[str, tuple]] = None,
    omitted_views: Optional[List[str]] = None,
    coverage_gaps: Optional[List[str]] = None,
    selection_rationale: Optional[str] = None,
) -> Dict[str, Any]:
    """Freeze one fast candidate before response URL generation mutates it."""

    metadata = copy.deepcopy(document.meta)
    mime_type = metadata.pop(
        "mime_type", "video/mp4" if camera_config is not None else MimeType.TEXT.value
    )
    caption_score = metadata.pop("caption_score", None)
    media_uri = _canonical_media_uri(metadata, storage_template)
    if "source_url" in metadata:
        if media_uri:
            metadata["source_url"] = media_uri
        else:
            metadata.pop("source_url")

    # Customer metadata can use credential-like names for ordinary identifiers
    # (for example, scenario_token). Keep the strict durable-payload guard and
    # omit only the metadata fields it rejects, instead of losing the entire
    # candidate context. The original fast-search result remains unchanged.
    from ...common.refinement_jobs import (
        UnsafeRefinementSnapshot,
        validate_refinement_durable_payload,
    )

    safe_metadata = {}
    for key, value in metadata.items():
        try:
            validate_refinement_durable_payload({key: value}, path="candidate.metadata")
        except UnsafeRefinementSnapshot:
            continue
        safe_metadata[key] = value
    if len(safe_metadata) != len(metadata):
        logger.info(
            "Omitted %d metadata fields from the durable refinement candidate.",
            len(metadata) - len(safe_metadata),
        )
    metadata = safe_metadata

    coarse_score = document.score if document.score is not None else 0.0
    retrieval = RetrievedDocument(
        id=document.id,
        collection_id=collection_id,
        asset_url=None,
        content=document.content or "",
        score=coarse_score,
        caption_score=caption_score,
        metadata=metadata,
        mime_type=mime_type,
        # Embeddings are not consumed by query-conditioned refinement and can
        # be thousands of floats per candidate. Keep durable snapshots bounded.
        embedding=None,
    )
    snapshot = {
        "document_id": document.id,
        "coarse_rank": coarse_rank,
        "coarse_score": coarse_score,
        "retrieval": retrieval.model_dump(mode="json"),
        "media": {
            "uri": media_uri,
            "storage_secrets": storage_secrets,
            "storage_template": storage_template,
            "mime_type": mime_type,
            "byte_offset": metadata.get("byte_offset"),
            "byte_size": metadata.get("byte_size"),
            "generate_asset_url": generate_asset_url,
        },
    }
    if camera_config is not None:
        snapshot["camera_context"] = camera_refinement_context(
            camera_config,
            metadata["camera_view"],
            advice=camera_advice,
        ).model_dump(mode="json")
    if camera_documents is not None and camera_config is not None:
        snapshot["parent_clip_id"] = metadata["clip_id"]
        snapshot["camera_views"] = [
            _snapshot_candidate(
                collection_id=collection_id,
                document=view,
                coarse_rank=index,
                storage_template=(camera_storage or {}).get(view.id, (None, None))[1],
                storage_secrets=(camera_storage or {}).get(view.id, (None, None))[0],
                generate_asset_url=generate_asset_url,
                camera_config=camera_config,
                camera_advice=camera_advice,
            )
            for index, view in enumerate(camera_documents, start=1)
        ]
        timelines = [
            camera_view_timeline(view.meta, camera_config) for view in camera_documents
        ]
        aligned = all(item.offset_seconds is not None for item in timelines)
        alignment = camera_config.view_bundle.time_alignment if aligned else "unknown"
        context = snapshot["camera_context"]
        context.update(
            views=[
                camera_config.camera(view.meta["camera_view"]).model_dump()
                for view in camera_documents
            ],
            view_timelines=[item.model_dump() for item in timelines],
            time_alignment=alignment,
            omitted_views=omitted_views or [],
            coverage_gaps=coverage_gaps or [],
        )
        snapshot["retrieval"].update(
            parent_clip_id=metadata["clip_id"],
            camera_time_alignment=alignment,
            omitted_camera_views=omitted_views or [],
            camera_coverage_gaps=coverage_gaps or [],
            camera_selection_rationale=selection_rationale,
            camera_views=[
                RetrievedCameraView(
                    id=child["document_id"],
                    dataset_id=child["retrieval"]["dataset_id"],
                    camera_view=child["retrieval"]["metadata"]["camera_view"],
                    metadata=child["retrieval"]["metadata"],
                    mime_type=child["retrieval"]["mime_type"],
                    score=view.meta.get("_camera_weighted_score"),
                    time_offset_seconds=timeline.offset_seconds,
                ).model_dump(mode="json")
                for child, timeline, view in zip(
                    snapshot["camera_views"], timelines, camera_documents
                )
            ],
        )
    return snapshot


def _get_camera_advisor() -> CameraAdvisor:
    global _camera_advisor
    if _camera_advisor is None:
        _camera_advisor = CameraAdvisor()
    return _camera_advisor


def _get_caption_semantic_retriever(
    query_pipeline: Pipeline,
) -> CaptionSemanticRetriever:
    for document_store in get_document_stores(query_pipeline):
        if is_vector_document_store(document_store):
            retriever = _caption_semantic_retrievers.get(document_store)
            if retriever is None:
                retriever = CaptionSemanticRetriever(document_store=document_store)
                _caption_semantic_retrievers[document_store] = retriever
            return retriever

    raise HTTPException(
        status_code=500,
        detail="Caption semantic search requires a supported vector document store.",
    )


def _get_rank_metric_type(query_pipeline: Pipeline) -> Optional[str]:
    try:
        document_stores = get_document_stores(query_pipeline)
    except AttributeError:
        return None

    for document_store in document_stores:
        metric_type = getattr(document_store, "metric_type", None)
        if metric_type:
            return str(metric_type)
    return None


def clear_caption_semantic_retriever_cache() -> None:
    """Clear cached caption retrievers for tests or app lifecycle shutdown hooks."""
    _caption_semantic_retrievers.clear()


def _rewrite_caption_query(query: Optional[str]) -> List[str]:
    if not query:
        return []
    try:
        from src.haystack.components.caption.query_rewriter import (
            QueryRewriterComponent,
        )

        return QueryRewriterComponent().rewrite(query)
    except Exception as exc:
        logger.warning("Auto-rewrite failed, proceeding without variants: %s", exc)
        return []


def _use_caption_union(search_post_request: SearchRequest) -> bool:
    return search_post_request.rank_mode == "rrf"


PRESIGNED_TIMEOUT: Final[int] = 3600

_ALLOWED_EXPR_NODES = (
    ast.Expression,
    ast.Compare,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Eq,
    ast.NotEq,
)


def _evaluate_probability_expression(expression: str, p: float) -> bool:
    """Safely evaluate a probability expression like 'p > 0.9' or '0.3 < p < 0.7'."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        raise ValueError(f"Invalid probability expression syntax: {expression!r}")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_EXPR_NODES):
            raise ValueError(f"Unsupported operation in expression: {expression!r}")
        if isinstance(node, ast.Name) and node.id != "p":
            raise ValueError(
                f"Only variable 'p' is allowed in expression, got: {node.id!r}"
            )
    return bool(eval(compile(tree, "<string>", "eval"), {"__builtins__": {}, "p": p}))


def get_store() -> Any:
    """Delegates to the singleton AnnotationsStore in the annotations API.

    Per-request instantiation runs DDL on every call; the singleton
    avoids that and prevents Postgres connection exhaustion.
    """
    from src.visual_search.v1.apis.annotations import get_store as _get_store

    return _get_store()


def _annotation_filter_string(document_ids: List[str], pyramidal: bool = False) -> str:
    if pyramidal:
        return LogicalFilterClause.parse(
            clip_identity_filter(document_ids)
        ).convert_to_milvus()
    return f"id in {json.dumps(document_ids, separators=(',', ':'))}"


def _merge_annotation_filters(
    filters,
    annotation_document_ids: List[str],
    *,
    pyramidal: bool = False,
    exclude: bool = False,
):
    if not annotation_document_ids:
        return filters

    annotation_filter = _annotation_filter_string(annotation_document_ids, pyramidal)
    if exclude:
        annotation_filter = f"not ({annotation_filter})"
    if not filters:
        return annotation_filter
    if isinstance(filters, str):
        return f"({filters}) and ({annotation_filter})"

    existing = LogicalFilterClause.parse(filters).convert_to_milvus()
    return f"({existing}) and ({annotation_filter})"


def _camera_view_filters(
    filters,
    config: MultiCameraConfig,
    weights: Dict[str, float],
    *,
    explicit: bool = False,
    minimum_weight: float = 0.0,
):
    """Intersect user filters with observable views before the global ANN cut."""
    if config.advisor.view_selection == "all" and not explicit and minimum_weight == 0:
        return filters
    positive = [name for name in config.camera_names if weights.get(name, 0.0) > 0.0]
    # Disabled, failed or abstaining advisors preserve unweighted retrieval.
    if not positive:
        return filters
    relevant = [name for name in positive if weights[name] >= minimum_weight]
    camera_filter = "camera_view in " + json.dumps(relevant)
    if not filters:
        return camera_filter
    existing = (
        filters
        if isinstance(filters, str)
        else LogicalFilterClause.parse(filters).convert_to_milvus()
    )
    return f"({existing}) and ({camera_filter})"


def _parent_camera_documents(
    parents: List[HaystackDocument],
    *,
    query_pipeline: Pipeline,
    index_name: str,
    config: MultiCameraConfig,
    weights: Dict[str, float],
    filters: Any,
    excluded_ids: set,
    explicit: bool,
    minimum_weight: float = 0.0,
) -> tuple[Dict[str, List[HaystackDocument]], List[str]]:
    """Fetch selected sibling views by parent identity, never by ANN rank alone."""
    positive = [name for name in config.camera_names if weights.get(name, 0.0) > 0]
    names = (
        positive
        if positive and (explicit or config.advisor.view_selection == "relevant")
        else config.camera_names
    )
    if positive and minimum_weight > 0:
        names = [name for name in names if weights.get(name, 0.0) >= minimum_weight]
    names = sorted(
        names,
        key=lambda name: (-weights.get(name, 0.0), config.camera_names.index(name)),
    )
    by_parent = {
        doc.meta["clip_id"]: {doc.meta["camera_view"]: copy.deepcopy(doc)}
        for doc in parents
    }
    existing_filter = (
        filters
        if isinstance(filters, str)
        else (LogicalFilterClause.parse(filters).convert_to_milvus() if filters else "")
    )
    parent_ids = list(by_parent)
    stores = [
        store
        for store in get_document_stores(query_pipeline)
        if is_vector_document_store(store)
    ]
    for start in range(0, len(parent_ids), 128):
        expression = (
            "clip_id in "
            + json.dumps(parent_ids[start : start + 128])
            + " and camera_view in "
            + json.dumps(names)
        )
        if existing_filter:
            expression = f"({expression}) and ({existing_filter})"
        for store in stores:
            for view in store.filter_documents(
                collection_name=index_name, filters=expression
            ):
                if view.id in excluded_ids:
                    continue
                view.meta = normalize_camera_metadata(view.meta, config, canonical=True)
                clip_id, camera = view.meta["clip_id"], view.meta["camera_view"]
                if clip_id in by_parent and camera in names:
                    view.meta["camera_weight"] = weights.get(camera, 0.0)
                    by_parent[clip_id].setdefault(camera, view)
    result = {}
    for parent in parents:
        cameras = by_parent[parent.meta["clip_id"]]
        ordered = [parent.meta["camera_view"]] + [
            name for name in names if name != parent.meta["camera_view"]
        ]
        result[parent.id] = [cameras[name] for name in ordered if name in cameras]
    return result, names


async def _documents_to_retrievals(
    *,
    collection: Collection,
    search_post_request: SearchRequest,
    retrieved_documents: List[HaystackDocument],
) -> List[RetrievedDocument]:
    media_cdn_route = os.getenv("VIUS_CDN_ENDPOINT", None)
    retrievals = []
    storage_secrets = (
        collection.tags.get("storage-secrets", None) if collection.tags else None
    )

    if search_post_request.generate_asset_url and not storage_secrets:
        raise HTTPException(
            status_code=400,
            detail=(
                "Collection must have 'storage-secrets' tag for asset URL generation. "
                "Use 'local-env' for Docker Compose (reads from AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY env vars) "
                "or a Kubernetes secret name for EKS deployments."
            ),
        )

    credentials = None
    if search_post_request.generate_asset_url and storage_secrets is not None:
        credentials = await get_custom_aws_credentials(storage_secrets)

    for doc in retrieved_documents[: search_post_request.top_k]:
        presigned_url = None
        if search_post_request.generate_asset_url and collection.tags:
            if media_cdn_route:
                try:
                    presigned_url = _create_cdn_asset(collection, doc, media_cdn_route)
                except Exception as e:
                    logger.error("No asset available for this document.")
                    logger.error(e)
            else:
                try:
                    url = _resolve_storage_template(
                        doc.meta, collection.tags.get("storage-template")
                    )
                    if url:
                        presigned_url_obj = await get_presigned_url(url, credentials)
                        presigned_url = presigned_url_obj.presigned_url
                        if presigned_url and "source_url" in doc.meta:
                            doc.meta["source_url"] = presigned_url
                except Exception as e:
                    logger.error("No asset available for this document.")
                    logger.error(e)
                    presigned_url = None

        if search_post_request.generate_asset_url and presigned_url is None:
            presigned_url = await _generate_presigned_url_from_metadata(
                doc, credentials
            )
            if presigned_url and "source_url" in doc.meta:
                doc.meta["source_url"] = presigned_url

        mime_type = doc.meta.pop("mime_type", MimeType.TEXT.value)
        caption_score = doc.meta.pop("caption_score", None)
        retrievals.append(
            RetrievedDocument(
                id=doc.id,
                collection_id=collection.id,
                asset_url=presigned_url,
                content=doc.content or "",
                score=doc.score,
                caption_score=caption_score,
                metadata=doc.meta,
                mime_type=mime_type,
                embedding=doc.embedding,
            )
        )

    return retrievals


def create_s3_client(
    config: Config, credentials: Optional[Dict[str, str]]
) -> BaseClient:
    """Get s3 client based on environment variables."""
    if credentials is not None:
        kwargs = {
            "aws_access_key_id": credentials.get("aws_access_key_id", ""),
            "aws_secret_access_key": credentials.get("aws_secret_access_key", ""),
            "region_name": credentials.get("aws_region"),
            "config": config,
        }
        session_token = credentials.get("aws_session_token")
        if session_token:
            kwargs["aws_session_token"] = session_token

        endpoint = credentials.get("endpoint_url")
        if endpoint:  # add only when truthy
            kwargs["endpoint_url"] = endpoint

        return boto3.client("s3", **kwargs)
    return boto3.client("s3", config=config)


def _create_cdn_asset(collection, doc, media_cdn_route, *, storage_reference=None):
    presigned_url = None
    if storage_reference is None:
        storage_secrets = collection.tags.get("storage-secrets")
        storage_template = collection.tags.get("storage-template")
    else:
        storage_secrets, storage_template = storage_reference
    # storage-template: substitution and presigning required
    url = _resolve_storage_template(doc.meta, storage_template)
    if url:
        # storage-secrets: cdn required

        if storage_secrets:
            offset = int(doc.meta.get("byte_offset", 0))
            size = int(doc.meta.get("byte_size", 0))
            request_json = {
                "s3_url": url,
                "storage_secrets": storage_secrets,
                "pipeline": collection.pipeline,
            }
            if size:
                request_json["byte_range"] = [offset, offset + size]
            cdn_route = f"{media_cdn_route}/create_asset"
            response = requests.post(cdn_route, json=request_json)
            presigned_url = response.json()
    return presigned_url


class PresignedUrl(BaseModel):
    presigned_url: str


def bucket_and_key(s3_url: str) -> Dict[str, str]:
    """Extract bucket and key from s3 url."""
    if not s3_url.startswith("s3://"):
        raise HTTPException(
            status_code=400, detail="The s3_url must start with 's3://'"
        )
    bucket, key = s3_url[5:].split("/", 1)
    return {"Bucket": bucket, "Key": key}


async def get_custom_aws_credentials(storage_secrets: str) -> Dict[str, str]:
    """Get decrypted secrets from NVCF, Kubernetes, or local environment."""

    use_nvcf_assets_creds = os.environ.get("NGC_SECRETS_FILE_PATH")

    if use_nvcf_assets_creds:
        # Use the NVCFFileBasedSecretsManager
        nvcf_manager = NVCFFileBasedSecretsManager()
        secret_data = nvcf_manager.get_secrets()
        if secret_data is None:
            raise SecretsNotFoundError("Secrets not found!")
        return secret_data
    elif storage_secrets == "local-env":
        # Docker Compose / local development pattern
        # Read credentials from environment variables
        aws_access_key_id = os.environ.get("AWS_ACCESS_KEY_ID")
        aws_secret_access_key = os.environ.get("AWS_SECRET_ACCESS_KEY")
        aws_session_token = os.environ.get("AWS_SESSION_TOKEN")
        aws_region = os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
        endpoint_url = os.environ.get("AWS_ENDPOINT_URL")

        if not aws_access_key_id or not aws_secret_access_key:
            raise SecretsNotFoundError(
                "Local storage secrets require AWS_ACCESS_KEY_ID and "
                "AWS_SECRET_ACCESS_KEY environment variables"
            )

        credentials = {
            "aws_access_key_id": aws_access_key_id,
            "aws_secret_access_key": aws_secret_access_key,
            "aws_region": aws_region,
        }
        if aws_session_token:
            credentials["aws_session_token"] = aws_session_token
        if endpoint_url:
            credentials["endpoint_url"] = endpoint_url
        return credentials
    else:
        # Use Kubernetes secrets
        try:
            secret_data = get_k8s_secret(storage_secrets, namespace="default")
            return secret_data
        except Exception as e:
            # Raise a more informative exception with additional debugging data
            raise type(e)(
                f"Failed to retrieve Kubernetes secret '{storage_secrets}' in namespace 'default'. "
                f"Error: {str(e)}"
            )


async def get_presigned_url(
    s3_url: str, credentials: Dict[str, str] = None
) -> PresignedUrl:
    """Get presigned URL for s3 URL."""

    params = bucket_and_key(s3_url)
    if credentials is None:
        aws_region_name = os.getenv("AWS_REGION", None)
    else:
        aws_region_name = credentials["aws_region"]

    config_to_fix_url_403 = Config(
        region_name=aws_region_name,
        signature_version="s3v4",
        retries={
            "max_attempts": 10,
            # 'mode': 'standard'
        },
        s3={"addressing_style": "path"},
    )
    s3_client = create_s3_client(config_to_fix_url_403, credentials)
    try:
        presigned_url = s3_client.generate_presigned_url(
            "get_object", Params=params, ExpiresIn=PRESIGNED_TIMEOUT
        )
        return PresignedUrl(presigned_url=presigned_url)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


async def _generate_presigned_url_from_metadata(
    doc: HaystackDocument, credentials: Optional[Dict[str, str]] = None
) -> Optional[str]:
    """
    Generate a fresh presigned URL from document metadata.

    Handles both S3 URIs (bulk ingestion) and HTTP URLs (regular ingestion).
    Always refreshes URLs at search time to prevent expiry.

    Args:
        doc: Haystack document with metadata
        credentials: Optional AWS credentials

    Returns:
        Refreshed S3 URL, original non-S3 HTTP URL, or None if unavailable
    """
    source_url = doc.meta.get("source_url")
    if (
        not isinstance(source_url, str)
        or not source_url
        or _has_unresolved_placeholder(source_url)
    ):
        return None

    s3_uri = None

    if source_url.startswith("s3://"):
        # Direct S3 URI (cosmos-curate bulk ingest pattern)
        s3_uri = source_url
    elif source_url.startswith("http://") or source_url.startswith("https://"):
        # Refresh recognized S3 sources; other HTTP URLs already identify assets.
        try:
            parsed = urlparse(source_url)
            hostname = parsed.hostname or ""
            path = parsed.path.lstrip("/")
            port = parsed.port
            if not hostname:
                return None
            s3_host = re.fullmatch(
                r"(?:(?P<bucket>.+)\.)?s3"
                r"(?:-accelerate(?:\.dualstack)?"
                r"|(?:-fips)?(?:[.-](?:dualstack\.)?[a-z0-9-]+)?)"
                r"\.amazonaws\.com(?:\.cn)?",
                hostname,
            )
            configured_endpoint = (credentials or {}).get("endpoint_url") or os.getenv(
                "AWS_ENDPOINT_URL"
            )
            endpoint = urlparse(configured_endpoint) if configured_endpoint else None
            matches_endpoint = bool(
                endpoint
                and (parsed.scheme, hostname, port)
                == (endpoint.scheme, endpoint.hostname, endpoint.port)
                and endpoint.path in {"", "/"}
            )
            is_local_s3 = hostname == "localstack" or (
                hostname in {"localhost", "127.0.0.1"} and port == 4566
            )
            if s3_host and s3_host.group("bucket"):
                s3_uri = f"s3://{s3_host.group('bucket')}/{unquote(path)}"
            elif s3_host or is_local_s3 or matches_endpoint:
                if "/" in path:
                    bucket, key = path.split("/", 1)
                    s3_uri = f"s3://{bucket}/{unquote(key)}"
            else:
                return source_url
        except Exception as e:
            logger.warning(f"Could not parse bucket/key from HTTP URL: {e}")

    # Generate fresh presigned URL if we have an S3 URI
    if s3_uri:
        try:
            presigned_url_obj = await get_presigned_url(s3_uri, credentials)
            return presigned_url_obj.presigned_url
        except Exception as e:
            logger.error(f"Could not generate presigned URL for {s3_uri}: {e}")

    return None


async def _execute_fast_search(
    collection: Collection,
    pipeline: EnabledPipeline,
    search_post_request: SearchRequest,
    *,
    refinement_candidate_limit: Optional[int] = None,
) -> FastSearchExecution:
    """Run fast search and optionally freeze a bounded ordered candidate prefix."""

    if search_post_request.query is not None:
        validate_search_query(collection.pipeline, search_post_request.query)

    if refinement_candidate_limit is not None and refinement_candidate_limit < 1:
        raise ValueError("refinement_candidate_limit must be at least 1.")
    camera_config = get_multicamera_config(collection)
    if (
        search_post_request.camera_guidance
        or search_post_request.camera_weights is not None
        or search_post_request.camera_min_weight > 0
    ) and camera_config is None:
        raise HTTPException(
            status_code=422, detail="Camera guidance requires a multicamera collection."
        )
    if search_post_request.camera_weights is not None:
        unknown = set(search_post_request.camera_weights) - set(
            camera_config.camera_names
        )
        if unknown:
            raise HTTPException(
                status_code=422,
                detail="Camera weights contain names outside this collection's schema.",
            )
    query_pipeline: Pipeline = pipeline.query_pipeline
    query_pipeline_inputs = pipeline.query_pipeline_inputs

    index_name = create_safe_name(collection.id)

    search_params = (
        dict(search_post_request.search_params)
        if search_post_request.search_params
        else {}
    )
    is_pyramidal = "cosmos_pyramidal" in collection.pipeline
    defer_grouping = is_pyramidal and bool(
        search_post_request.clf or search_post_request.classifier_label
    )
    # Filtering must see individual windows, including alternatives to a clip
    # representative that the classifier rejects. Group only surviving windows.
    group_by_field = "parent_clip_id" if is_pyramidal and not defer_grouping else None
    if "cradio_pyramid" in collection.pipeline:
        search_params["group_by_field"] = "image_id"
    elif is_pyramidal:
        if defer_grouping:
            search_params.pop("group_by_field", None)
        else:
            search_params["group_by_field"] = "parent_clip_id"

    # Companion caption vectors have clip IDs, not temporal-window group fields.
    caption_search_params = dict(search_params)
    if is_pyramidal:
        caption_search_params.pop("group_by_field", None)

    def _milvus_store():
        for ds in get_document_stores(query_pipeline):
            if is_vector_document_store(ds):
                return ds
        return None

    # Compute advice before annotation filters can return an empty result.
    is_multicam = camera_config is not None
    camera_advice = None
    camera_weights = {}
    effective_top_k = search_post_request.top_k
    if defer_grouping:
        # Removing ANN grouping makes temporal windows consume the candidate
        # budget. Keep bounded headroom for filtering and final clip grouping.
        effective_top_k = min(search_post_request.top_k * 10, 16384)
    if is_multicam:
        from ...common.models import TextQuery

        queries = search_post_request.query
        queries = queries if isinstance(queries, list) else [queries]
        camera_query = "\n".join(q.text for q in queries if isinstance(q, TextQuery))
        camera_query = (
            camera_query
            or search_post_request.caption_query
            or search_post_request.caption_semantic_query
            or ""
        )
        try:
            if search_post_request.camera_weights is not None:
                camera_advice = CameraAdvice(
                    status="ready",
                    source="user",
                    weights={
                        name: search_post_request.camera_weights.get(name, 0.0)
                        for name in camera_config.camera_names
                    },
                    rationale="Using your camera priorities for this query.",
                    guidance=search_post_request.camera_guidance,
                    default_guidance=camera_config.advisor.default_guidance,
                )
            else:
                camera_advice = _get_camera_advisor().recommend(
                    camera_query,
                    camera_config,
                    guidance=search_post_request.camera_guidance,
                )
            camera_weights = camera_advice.weights
        except Exception:
            logger.exception("Camera advisor failed, proceeding without weights")
            camera_advice = CameraAdvice(
                status="unavailable",
                guidance=search_post_request.camera_guidance,
                rationale="Camera advisor failed; search used all views without camera preferences.",
                default_guidance=camera_config.advisor.default_guidance,
            )

    # --- Annotation label filtering (pre-retrieval) ---
    project_ids = (
        list(search_post_request.project_source)
        if search_post_request.project_source
        else None
    )

    annotation_filtered_ids = []
    if search_post_request.annotation_labels:
        annotation_filtered_ids = get_store().get_document_ids_for_labels(
            collection.id,
            list(search_post_request.annotation_labels),
            project_ids=project_ids,
        )
        if not annotation_filtered_ids:
            return FastSearchExecution(
                response=SearchResponse(retrievals=[], camera_advice=camera_advice),
                candidates=[],
            )

    excluded_ids = set()
    if search_post_request.exclude_annotation_labels:
        excluded_ids = set(
            get_store().get_document_ids_excluded_by_labels(
                collection.id,
                list(search_post_request.exclude_annotation_labels),
                project_ids=project_ids,
            )
        )
        if annotation_filtered_ids:
            annotation_filtered_ids = [
                doc_id
                for doc_id in annotation_filtered_ids
                if doc_id not in excluded_ids
            ]
            if not annotation_filtered_ids:
                return FastSearchExecution(
                    response=SearchResponse(retrievals=[], camera_advice=camera_advice),
                    candidates=[],
                )

    if is_pyramidal and (annotation_filtered_ids or excluded_ids):
        document_store = _milvus_store()
        if document_store is not None:
            annotation_filtered_ids = sorted(
                resolve_annotation_clip_ids(
                    document_store, index_name, annotation_filtered_ids
                )
            )
            excluded_ids = resolve_annotation_clip_ids(
                document_store, index_name, excluded_ids
            )

    combined_filters = _merge_annotation_filters(
        search_post_request.filters,
        annotation_filtered_ids,
        pyramidal=is_pyramidal,
    )
    if excluded_ids:
        combined_filters = _merge_annotation_filters(
            combined_filters,
            sorted(excluded_ids),
            pyramidal=is_pyramidal,
            exclude=True,
        )

    # Client-supplied variants take precedence. Otherwise auto_rewrite uses the
    # same Cosmos Reason microservice as caption generation, multicam, and refinement.
    caption_extra_queries = search_post_request.caption_extra_queries
    if (
        search_post_request.auto_rewrite
        and not caption_extra_queries
        and search_post_request.caption_query
    ):
        caption_extra_queries = _rewrite_caption_query(
            search_post_request.caption_query
        )

    # Apply camera selection before retrieval and clip grouping.
    if is_multicam:
        effective_top_k = min(
            search_post_request.top_k * len(camera_config.cameras), 16384
        )
        combined_filters = _camera_view_filters(
            combined_filters,
            camera_config,
            camera_weights,
            explicit=search_post_request.camera_weights is not None,
            minimum_weight=search_post_request.camera_min_weight,
        )
        # Select views using their weights before grouping them by clip.
        search_params.pop("group_by_field", None)

    # Preserve semantic caption headroom while allowing for per-view identities
    # before multicamera parent grouping, within the caption ANN result limit.
    caption_candidate_top_k = min(
        max(search_post_request.top_k * 10, effective_top_k), 10_000
    )

    # --- Search execution ---
    # Two independent retrievers (symmetric): the vector pipeline and the caption
    # BM25 retriever (CaptionBM25Retriever). Each returns its own TopK docs; the
    # combined route intersects or RRF-fuses the two ranked lists (fuse_vector_caption).
    needs_embeddings = (
        search_post_request.reconstruct
        or bool(search_post_request.classifier_label)
        or bool(search_post_request.clf)
    )
    has_semantic_query = search_post_request.query is not None
    has_caption = bool(search_post_request.caption_query)
    preserves_rank_scores = search_post_request.rank_mode in {"primary_score", "rrf"}
    caption_semantic_only = (
        search_post_request.caption_semantic_query
        and not has_semantic_query
        and not has_caption
    )

    def _caption_docs(top_k: int) -> List[HaystackDocument]:
        from src.visual_search.v1.apis.captions import get_caption_store

        return CaptionBM25Retriever().run(
            caption_store=get_caption_store(collection_id=collection.id),
            milvus_store=_milvus_store(),
            index_name=index_name,
            caption_query=search_post_request.caption_query,
            caption_extra_queries=caption_extra_queries,
            top_k=top_k,
            filters=combined_filters,
            group_by_field=group_by_field,
            return_embedding=needs_embeddings,
        )["documents"]

    use_caption_union = _use_caption_union(search_post_request)

    if caption_semantic_only:
        retriever = _get_caption_semantic_retriever(query_pipeline)
        try:
            result = retriever.search(
                collection_id=collection.id,
                collection_name=index_name,
                caption_semantic_query=search_post_request.caption_semantic_query,
                top_k=caption_candidate_top_k,
                search_params=caption_search_params,
                filters=combined_filters if combined_filters else None,
                group_by_field=group_by_field,
                preserve_scores=preserves_rank_scores,
                return_embedding=needs_embeddings,
            )
        except CaptionEmbeddingProvenanceError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except CaptionEmbeddingProvenanceUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except CaptionEmbeddingsNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except CaptionEmbeddingNIMError as exc:
            raise HTTPException(
                status_code=503,
                detail="Caption embedding microservice not available.",
            ) from exc
        retrieved_documents = result["documents"]
    elif not has_semantic_query and has_caption:
        # Caption-only: the caption retriever returns its own BM25-ranked TopK.
        # No BM25 matches -> empty results (never a whole-collection scan, which
        # would be slow and exceed Milvus's query result-window limit at scale).
        retrieved_documents = _caption_docs(effective_top_k)
    else:
        # Vector retriever: run the pipeline as a PURE vector search (no caption
        # args), so it returns an unmodified vector TopK.
        try:
            retrieved_documents: List[HaystackDocument] = run_query_pipeline(
                query_pipeline,
                query_pipeline_inputs,
                query=search_post_request.query,
                index_name=index_name,
                collection_id=collection.id,
                search_params=search_params,
                filters=combined_filters,
                top_k=effective_top_k,
                reconstruct=needs_embeddings,
                # Filtering below covers all retrieval paths, including caption
                # candidates and templates without a classifier component.
                clf={},
                defer_grouping=defer_grouping,
            )
        except (CosmosEmbedInputError, ClassifierInputError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        if is_pyramidal:
            retrieved_documents = union_ranked_documents(
                retrieved_documents, group_by_field=group_by_field
            )
        if preserves_rank_scores:
            attach_semantic_text_scores(
                retrieved_documents,
                metric_type=_get_rank_metric_type(query_pipeline),
            )
        if has_caption:
            from src.visual_search.v1.apis.captions import get_caption_store

            if not use_caption_union:
                # Intersection: keep vector docs whose caption ALSO matches the
                # keyword (membership in the FULL BM25 match set, not just the
                # caption TopK). Resolve identities across the collection first.
                id_to_score = bm25_scores(
                    get_caption_store(collection_id=collection.id),
                    search_post_request.caption_query,
                    caption_extra_queries,
                )
                retrieved_documents = intersect_vector_caption(
                    vector_docs=retrieved_documents,
                    id_to_score=id_to_score,
                    top_k=effective_top_k,
                    milvus_store=_milvus_store(),
                    index_name=index_name,
                )
            else:
                caption_docs = _caption_docs(effective_top_k)
                retrieved_documents = union_ranked_documents(
                    retrieved_documents, caption_docs, group_by_field=group_by_field
                )

    # --- Post-retrieval: caption semantic ANN combine ---
    if search_post_request.caption_semantic_query and not caption_semantic_only:
        retriever = _get_caption_semantic_retriever(query_pipeline)
        try:
            if use_caption_union:
                result = retriever.search(
                    collection_id=collection.id,
                    collection_name=index_name,
                    caption_semantic_query=search_post_request.caption_semantic_query,
                    top_k=caption_candidate_top_k,
                    search_params=caption_search_params,
                    filters=combined_filters if combined_filters else None,
                    group_by_field=group_by_field,
                    preserve_scores=preserves_rank_scores,
                    return_embedding=needs_embeddings,
                )
                retrieved_documents = union_ranked_documents(
                    retrieved_documents,
                    result["documents"],
                    group_by_field=group_by_field,
                )
            else:
                result = retriever.run(
                    collection_id=collection.id,
                    documents=retrieved_documents,
                    collection_name=index_name,
                    caption_semantic_query=search_post_request.caption_semantic_query,
                    top_k=caption_candidate_top_k,
                    preserve_scores=preserves_rank_scores,
                    filters=combined_filters if combined_filters else None,
                    group_by_field=group_by_field,
                )
                retrieved_documents = result["documents"]
        except CaptionEmbeddingProvenanceError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except CaptionEmbeddingProvenanceUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except CaptionEmbeddingsNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except CaptionEmbeddingNIMError as exc:
            raise HTTPException(
                status_code=503,
                detail="Caption embedding microservice not available.",
            ) from exc

    # Filter every retrieval path before choosing a representative per clip.
    if search_post_request.clf:
        # Caption results can outlive their visual vectors. Match named
        # classifier scoring by excluding candidates that cannot be evaluated.
        retrieved_documents = [
            doc for doc in retrieved_documents if doc.embedding is not None
        ]
        try:
            retrieved_documents = LinearClassifierFilter().run(
                retrieved_documents, clf=search_post_request.clf, reconstruct=True
            )["documents"]
        except ClassifierInputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    # Apply classifier scoring and filtering
    if search_post_request.classifier_label:
        clf_data = get_store().load_classifier(
            collection.id, search_post_request.classifier_label
        )
        if clf_data is None:
            raise HTTPException(
                status_code=404,
                detail=f"Classifier '{search_post_request.classifier_label}' not found for this collection.",
            )
        coef = clf_data["coef"][0]  # shape: (n_features,)
        intercept = clf_data["intercept"][0]

        expression = search_post_request.probability_expression
        if expression:
            # Validate expression once before scoring
            try:
                _evaluate_probability_expression(expression, 0.5)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))

        filtered = []
        for doc in retrieved_documents:
            if doc.embedding is None:
                continue
            logit = sum(e * c for e, c in zip(doc.embedding, coef)) + intercept
            p = 1.0 / (1.0 + math.exp(-logit))
            if expression:
                try:
                    if not _evaluate_probability_expression(expression, p):
                        continue
                except Exception:
                    continue
            doc.meta["classifier_score"] = round(p, 4)
            filtered.append(doc)

        retrieved_documents = filtered
    if is_pyramidal:
        retrieved_documents = union_ranked_documents(
            retrieved_documents, group_by_field="parent_clip_id"
        )

    # --- Post-retrieval: multicam reranking ---
    if is_multicam:
        retrieved_documents = [
            doc for doc in retrieved_documents if doc.id not in excluded_ids
        ]
        for document in retrieved_documents:
            document.meta = normalize_camera_metadata(
                document.meta, camera_config, canonical=True
            )
        retrieved_documents = rerank_multicam(
            retrieved_documents,
            camera_weights,
        )
        if camera_weights:
            import json as _json

            weights_json = _json.dumps(camera_weights)
            for doc in retrieved_documents:
                doc.meta["camera_advisor_weights"] = weights_json

    # --- Post-retrieval: exclude annotation labels ---
    if excluded_ids:
        retrieved_documents = [
            doc
            for doc in retrieved_documents
            if not (
                {doc.id, clip_identity(doc), str(doc.meta.get("source_id", ""))}
                & excluded_ids
                if is_pyramidal
                else doc.id in excluded_ids
            )
        ]

    # Classifier evaluation needs embeddings internally, not in the response.
    if not search_post_request.reconstruct and (
        search_post_request.clf or search_post_request.classifier_label
    ):
        for doc in retrieved_documents:
            doc.embedding = None

    if search_post_request.rank_mode == "primary_score":
        retrieved_documents = primary_score_rank_documents(retrieved_documents)
    elif search_post_request.rank_mode == "rrf":
        retrieved_documents = rrf_rank_documents(retrieved_documents)
    retrieved_documents = retrieved_documents[: search_post_request.top_k]
    if is_pyramidal:
        retrieved_documents = [
            clip_response_document(doc) for doc in retrieved_documents
        ]

    parent_views: Dict[str, List[HaystackDocument]] = {}
    selected_view_names: List[str] = []
    if is_multicam and camera_config.view_bundle.enabled and retrieved_documents:
        try:
            parent_views, selected_view_names = await run_in_threadpool(
                _parent_camera_documents,
                retrieved_documents,
                query_pipeline=query_pipeline,
                index_name=index_name,
                config=camera_config,
                weights=camera_weights,
                filters=combined_filters,
                excluded_ids=excluded_ids,
                explicit=search_post_request.camera_weights is not None,
                minimum_weight=search_post_request.camera_min_weight,
            )
        except Exception:
            logger.exception(
                "Could not fetch sibling camera views; returning primary views only."
            )
            selected_view_names = [
                name
                for name in camera_config.camera_names
                if not camera_weights or camera_weights.get(name, 0) > 0
            ]
            parent_views = {doc.id: [copy.deepcopy(doc)] for doc in retrieved_documents}

    media_cdn_route = os.getenv("VIUS_CDN_ENDPOINT", None)
    retrievals = []
    refinement_candidates: List[Dict[str, Any]] = []
    refinement_capture_failed = False

    # Pre-fetch credentials for all unique dataset_ids and for the collection itself.
    # This avoids redundant registry lookups when multiple docs share the same dataset.
    _credentials_cache: Dict[str, Optional[Dict]] = {}

    async def _get_credentials_for_secrets(
        secrets_key: Optional[str],
    ) -> Optional[Dict]:
        if not secrets_key:
            return None
        if secrets_key not in _credentials_cache:
            try:
                _credentials_cache[secrets_key] = await get_custom_aws_credentials(
                    secrets_key
                )
            except Exception as e:
                logger.error("Failed to fetch credentials for %s: %s", secrets_key, e)
                _credentials_cache[secrets_key] = None
        return _credentials_cache[secrets_key]

    def _storage_reference(
        doc: HaystackDocument,
    ) -> tuple[Optional[str], Optional[str]]:
        """Return named storage configuration without resolving credentials."""

        dataset_id = doc.meta.get("_dataset_id")
        if dataset_id:
            try:
                dataset = db_models.get_dataset(dataset_id)
                return dataset.storage_secrets, dataset.storage_template
            except Exception:
                pass
        secrets = collection.tags.get("storage-secrets") if collection.tags else None
        template = collection.tags.get("storage-template") if collection.tags else None
        return secrets, template

    async def _resolve_storage(doc: HaystackDocument):
        """Return storage reference plus credentials for URL generation."""

        secrets, template = _storage_reference(doc)
        creds = await _get_credentials_for_secrets(secrets)
        return secrets, template, creds

    for coarse_rank, doc in enumerate(retrieved_documents, start=1):
        camera_documents = parent_views.get(doc.id)
        other_documents = []
        coverage_gaps = []
        selection_rationale = None
        if camera_documents is not None:
            selected, coverage_gaps, selection_rationale = select_camera_views(
                [view.meta["camera_view"] for view in camera_documents],
                doc.meta["camera_view"],
                camera_advice,
                camera_config.view_bundle.max_views,
            )
            by_camera = {view.meta["camera_view"]: view for view in camera_documents}
            other_documents = [
                view
                for view in camera_documents
                if view.meta["camera_view"] not in selected
            ]
            camera_documents = [by_camera[name] for name in selected]
        camera_storage = {
            view.id: _storage_reference(view)
            for view in [*(camera_documents or []), *other_documents]
        }
        available_names = {view.meta["camera_view"] for view in camera_documents or []}
        omitted_views = [
            name for name in selected_view_names if name not in available_names
        ]
        for view in camera_documents or []:
            view.meta.setdefault("mime_type", "video/mp4")
        presigned_url = None
        storage_secrets = None
        storage_template = None
        credentials = None
        if search_post_request.generate_asset_url:
            storage_secrets, storage_template, credentials = await _resolve_storage(doc)
        should_capture_candidate = (
            refinement_candidate_limit is not None
            and coarse_rank <= refinement_candidate_limit
        )
        if not search_post_request.generate_asset_url and should_capture_candidate:
            storage_secrets, storage_template = _storage_reference(doc)

        if should_capture_candidate and not refinement_capture_failed:
            try:
                refinement_candidates.append(
                    _snapshot_candidate(
                        collection_id=collection.id,
                        document=doc,
                        coarse_rank=coarse_rank,
                        storage_template=storage_template,
                        storage_secrets=storage_secrets,
                        generate_asset_url=bool(search_post_request.generate_asset_url),
                        camera_config=camera_config,
                        camera_advice=camera_advice,
                        camera_documents=camera_documents,
                        camera_storage=camera_storage,
                        omitted_views=omitted_views,
                        coverage_gaps=coverage_gaps,
                        selection_rationale=selection_rationale,
                    )
                )
            except Exception:
                # Contexts must contain the complete ordered prefix. Abandon a
                # partial capture while preserving the successful fast result.
                refinement_candidates.clear()
                refinement_capture_failed = True
                logger.exception(
                    "Could not snapshot fast-search candidates for collection %s; "
                    "returning results without refinement_context.",
                    collection.id,
                )

        public_views: List[RetrievedCameraView] = []
        other_public_views: List[RetrievedCameraView] = []
        timelines = []
        selected_ids = {view.id for view in camera_documents or []}
        for view in [*(camera_documents or []), *other_documents]:
            secrets, template = camera_storage[view.id]
            view_metadata = copy.deepcopy(view.meta)
            view_url = None
            if search_post_request.generate_asset_url:
                creds = await _get_credentials_for_secrets(secrets)
                uri = _canonical_media_uri(view_metadata, template)
                try:
                    if media_cdn_route and collection.tags:
                        view_url = _create_cdn_asset(
                            collection,
                            view,
                            media_cdn_route,
                            storage_reference=(secrets, template),
                        )
                    if view_url is None:
                        if uri and uri.startswith("s3://"):
                            view_url = (
                                await get_presigned_url(uri, creds)
                            ).presigned_url
                        elif uri and uri.startswith(("https://", "http://")):
                            view_url = uri
                except Exception:
                    logger.warning(
                        "Could not generate an asset URL for a sibling view."
                    )
            if view_url:
                view_metadata["source_url"] = view_url
            timeline = camera_view_timeline(view.meta, camera_config)
            if view.id in selected_ids:
                timelines.append(timeline)
            target_views = (
                public_views if view.id in selected_ids else other_public_views
            )
            target_views.append(
                RetrievedCameraView(
                    id=view.id,
                    camera_view=view.meta["camera_view"],
                    asset_url=view_url,
                    metadata=view_metadata,
                    mime_type=view.meta.get("mime_type", "video/mp4"),
                    score=view.meta.get("_camera_weighted_score"),
                    time_offset_seconds=timeline.offset_seconds,
                )
            )

        if search_post_request.generate_asset_url:
            if media_cdn_route and collection.tags:
                try:
                    presigned_url = _create_cdn_asset(
                        collection,
                        doc,
                        media_cdn_route,
                        storage_reference=(storage_secrets, storage_template),
                    )
                except Exception as e:
                    logger.error("No asset available for this document.")
                    logger.error(e)
            elif storage_template:
                try:
                    url = _resolve_storage_template(doc.meta, storage_template)
                    if url:
                        presigned_url_obj = await get_presigned_url(url, credentials)
                        presigned_url = presigned_url_obj.presigned_url
                        if presigned_url:
                            doc.meta["source_url"] = presigned_url
                except Exception as e:
                    logger.error("No asset available for this document.")
                    logger.error(e)
                    presigned_url = None

        # Fallback: refresh presigned URLs from metadata (bulk ingest / regular ingest)
        if search_post_request.generate_asset_url and presigned_url is None:
            presigned_url = await _generate_presigned_url_from_metadata(
                doc, credentials
            )
            if presigned_url:
                doc.meta["source_url"] = presigned_url

        mime_type = doc.meta.pop("mime_type", MimeType.TEXT.value)
        caption_score = doc.meta.pop("caption_score", None)
        retrievals.append(
            RetrievedDocument(
                id=doc.id,
                collection_id=collection.id,
                asset_url=presigned_url,
                content=doc.content or "",
                score=doc.score if doc.score is not None else 0.0,
                caption_score=caption_score,
                metadata=doc.meta,
                mime_type=mime_type,
                embedding=doc.embedding,
                parent_clip_id=(
                    doc.meta.get("clip_id") if camera_documents is not None else None
                ),
                camera_views=public_views,
                camera_time_alignment=(
                    (
                        camera_config.view_bundle.time_alignment
                        if timelines
                        and all(item.offset_seconds is not None for item in timelines)
                        else "unknown"
                    )
                    if camera_documents is not None
                    else None
                ),
                omitted_camera_views=(
                    omitted_views if camera_documents is not None else []
                ),
                other_camera_views=other_public_views,
                camera_selection_rationale=selection_rationale,
                camera_coverage_gaps=coverage_gaps,
            )
        )
    logger.info(f"Returning {len(retrievals)} documents.")
    return FastSearchExecution(
        response=SearchResponse(retrievals=retrievals, camera_advice=camera_advice),
        candidates=refinement_candidates,
    )


def _refinement_candidate_limit() -> Optional[int]:
    """Return the context cap only when a refinement runner is enabled."""

    try:
        require_supported_runner_mode()
        return refinement_max_candidates()
    except RefinementRuntimeUnavailable as exc:
        if exc.code == "REFINEMENT_DISABLED":
            logger.debug("Refinement context capture is disabled.")
        else:
            logger.error(
                "Refinement context capture is unavailable: %s",
                exc.message,
            )
        return None


async def _persist_refinement_context(
    *,
    collection_id: str,
    candidates: List[Dict[str, Any]],
) -> Optional[RefinementContext]:
    """Best-effort persistence that never turns fast-search success into failure."""

    if not candidates:
        return None

    try:
        ttl_seconds = refinement_context_ttl_seconds()

        def _create_context():
            # Import lazily so the common fast-search helper remains independent
            # from the refinement router and its PostgreSQL client lifecycle.
            from .refinements import get_refinement_job_store

            return get_refinement_job_store().create_context(
                collection_id=collection_id,
                candidates=candidates,
                owner_subject=None,
                ttl_seconds=ttl_seconds,
            )

        context = await run_in_threadpool(_create_context)
        return context.to_contract()
    except Exception:
        logger.exception(
            "Could not persist a refinement context for collection %s; "
            "returning fast results without refinement_context.",
            collection_id,
        )
        return None


async def search(
    collection: Collection,
    pipeline: EnabledPipeline,
    search_post_request: SearchRequest,
) -> SearchResponse:
    """Run shared fast search without submitting refinement work."""

    execution = await _execute_fast_search(
        collection,
        pipeline,
        search_post_request,
    )
    return execution.response


@router.post(
    "/collections/{collection_id}/search",
    responses={
        **error_responses(400, 404, 409, 422, 500, 503),
        200: {
            "description": "Search results across specified collection.",
        },
    },
    tags=["Retrieval"],
    summary="Search within a collection",
    operation_id="search_collection",
    response_model=SearchResponse,
)
async def search_collection(
    collection: Collection = GetCollectionModel,
    pipeline: EnabledPipeline = GetPipeline,
    search_post_request: SearchRequest = Body(..., description=""),
) -> SearchResponse:
    """Return fast results and, when available, a reusable candidate context.

    Caption semantic search returns HTTP 409 for unknown or mismatched embedding
    provenance and HTTP 503 when PostgreSQL provenance storage is unavailable.
    """

    candidate_limit = _refinement_candidate_limit()
    execution = await _execute_fast_search(
        collection,
        pipeline,
        search_post_request,
        refinement_candidate_limit=candidate_limit,
    )
    candidates = (
        execution.candidates[:candidate_limit] if candidate_limit is not None else []
    )
    context = await _persist_refinement_context(
        collection_id=collection.id,
        candidates=candidates,
    )
    return SearchResponse(
        retrievals=execution.response.retrievals,
        refinement_context=context,
        camera_advice=execution.response.camera_advice,
    )


@router.post(
    "/retrieval",
    responses={
        **error_responses(400, 404, 409, 422, 500, 503),
        200: {
            "description": "Search results across multiple collections.",
            "model": SearchResponse,
        },
    },
    tags=["Retrieval"],
    summary="Retrieve results from multiple collections",
    description=(
        "Runs fast retrieval across multiple collections. This endpoint does not "
        "submit refinement jobs. RadiusSearch is represented in the request "
        "schema for compatibility but is not implemented and returns HTTP 422. "
        "Mixed-pipeline reranking and unknown requested metadata keys return HTTP 400. "
        "Caption semantic search returns HTTP 409 for unknown or mismatched embedding "
        "provenance and HTTP 503 when PostgreSQL provenance storage is unavailable."
    ),
    operation_id="retrieval",
)
async def retrieval(
    retrieval_query: RetrievalQuery = Body(...),
):
    # Radius search not supported
    if isinstance(retrieval_query.params, RadiusSearch):
        raise HTTPException(
            status_code=422,
            detail="Radius search is currently not implemented.",
        )
    # Gather the collections that will be used by the pipelines
    # In the search function
    all_retrievals = []
    lookup = list_collections()
    collections = [c for c in lookup if c.id in retrieval_query.collections]
    search_request = SearchRequest(
        query=retrieval_query.query,
        top_k=retrieval_query.params.nb_neighbors,
        filters=retrieval_query.params.filters,
        search_params=retrieval_query.params.search_params,
        generate_asset_url=retrieval_query.generate_asset_url,
        reconstruct=retrieval_query.params.reconstruct,
    )
    # Gather the pipelines
    pipelines = [pipeline_handler(collection) for collection in collections]
    # Query the search endpoint
    for collection, pipeline in zip(collections, pipelines):
        search_response = await search(collection, pipeline, search_request)
        all_retrievals.extend(search_response.retrievals)

    # Rerank if pipelines all the same type or error
    if retrieval_query.rerank and len(all_retrievals) > 1:
        if len(set(pipeline.id for pipeline in pipelines)) == 1:
            all_retrievals.sort(reverse=True)
        else:
            raise HTTPException(
                status_code=400,
                detail="Re-ranking is not supported for mixed pipelines.",
            )

    # Handle payload keys
    if retrieval_query.payload_keys is None:
        # Return all metadata keys
        pass
    elif retrieval_query.payload_keys == []:
        # Return no metadata keys
        for retrieval in all_retrievals:
            retrieval.metadata = {}
    else:
        # Validate that all keys are valid, and delete all others

        # Delete all the metadata keys except those specified by payload_keys
        # This approach really doesn't scale - if we're returning 10,000 rows
        # then there'll be substantial time just checking on payload keys,
        # possibly more time than is spent transmitting them.
        # This is the kind of logic that should be pushed down to the database
        # layer, where it can be done in a single operation, or be done using
        # a cudf-backed database for much more performance. Right now the
        # results are a dictionary returned by the pipeline, so improving
        # performance is a more serious refactor.

        for retrieval in all_retrievals:
            new_meta = {}
            for key in (
                retrieval_query.payload_keys if retrieval_query.payload_keys else []
            ):
                if key not in retrieval.metadata:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Key {key} not found in metadata.",
                    )
                new_meta[key] = retrieval.metadata[key]
            retrieval.metadata = new_meta

    return SearchResponse(retrievals=all_retrievals)
