# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
CDS Telemetry Middleware -- captures application-level search metrics.

Records query text, filters, search params, feature usage, and result
counts as Prometheus metrics. Works alongside the existing
prometheus-fastapi-instrumentator which handles HTTP-level metrics.

Requires PROMETHEUS_MULTIPROC_DIR env var to be set on the container
so all gunicorn workers share aggregated metric values.
"""

import json
import time
from typing import Any, Dict, Optional

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from src.visual_search.logger import logger
from src.visual_search.v1.apis.telemetry_store import inc_counter, observe_histogram


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _classify_endpoint(path: str) -> Optional[str]:
    """Map a request path to a telemetry endpoint label."""
    if "/search" in path and "/collections/" in path:
        return "search"
    if "/retrieval" in path:
        return "retrieval"
    if "/search_refinement/train" in path:
        return "refinement"
    if "/linear_probe" in path:
        return "linear_probe"
    if "/documents" in path and "/collections/" in path:
        return "documents"
    if "/collections" in path and "/documents" not in path and "/search" not in path:
        return "collections"
    if "/insert-data" in path:
        return "bulk_ingest"
    return None


def _classify_source(headers: dict) -> str:
    referer = headers.get("referer", "")
    origin = headers.get("origin", "")
    user_agent = headers.get("user-agent", "")
    if "cosmos-dataset-search" in referer or "cosmos-dataset-search" in origin:
        return "ui"
    if "python-requests" in user_agent or "curl" in user_agent:
        return "api"
    if referer or origin:
        return "browser"
    return "unknown"


def _extract_query_info(body: Dict[str, Any]) -> tuple:
    """Returns (query_text, query_type)."""
    query = body.get("query", {})
    if isinstance(query, dict):
        if "text" in query:
            return (str(query["text"])[:80], "text")
        if "embedding" in query:
            return ("(embedding)", "embedding")
        if "video" in query:
            return ("(video)", "video")
        if "video_frames" in query:
            return ("(video_frames)", "video_frames")
    elif isinstance(query, list) and query:
        first = query[0] if isinstance(query[0], dict) else {}
        for qtype in ("text", "embedding", "video", "video_frames"):
            if qtype in first:
                val = str(first[qtype])[:80] if qtype == "text" else f"({qtype})"
                return (val, qtype)
    return ("(unknown)", "unknown")


def _extract_filter_fields(filters) -> None:
    if not filters:
        inc_counter("cds_filter_format_total", {"format": "none"})
        return

    if isinstance(filters, str):
        inc_counter("cds_filter_format_total", {"format": "string"})
        for op in ("==", "!=", ">=", "<=", ">", "<", " in ", " not in ", " like ", " or ", " and ", "not "):
            if op in filters:
                inc_counter("cds_filter_usage_total", {"filter_field": "(string)", "filter_operator": op.strip()})
        return

    inc_counter("cds_filter_format_total", {"format": "dict"})
    if isinstance(filters, dict):
        if "conditions" in filters:
            op = filters.get("operator", "AND")
            inc_counter("cds_filter_usage_total", {"filter_field": "(logical)", "filter_operator": str(op)})
            for cond in filters.get("conditions", []):
                _extract_filter_fields(cond)
        elif "field" in filters:
            inc_counter("cds_filter_usage_total", {
                "filter_field": str(filters.get("field", ""))[:40],
                "filter_operator": str(filters.get("operator", ""))[:10],
            })


def _extract_search_params(params: Dict[str, Any]) -> None:
    if not params:
        return
    for key, val in params.items():
        inc_counter("cds_search_param_usage_total", {"param_name": str(key)[:20], "param_value": str(val)[:20]})


# ---------------------------------------------------------------------------
# The middleware
# ---------------------------------------------------------------------------

class CdsTelemetryMiddleware(BaseHTTPMiddleware):
    """
    Captures CDS-specific telemetry from search requests.
    Only processes POST requests to tracked endpoints.
    Reads the request body, records metrics, then passes through.
    """

    async def dispatch(self, request: Request, call_next) -> Response:
        path = request.url.path
        endpoint = _classify_endpoint(path)

        # Track non-POST ops (GET collections, DELETE) as simple counters
        if request.method != "POST":
            if endpoint:
                inc_counter("cds_endpoint_usage_total", {"endpoint": f"{request.method.lower()}_{endpoint}"})
            return await call_next(request)

        if not endpoint:
            return await call_next(request)

        # Read and cache the request body so downstream can re-read it
        body_bytes = await request.body()
        body: Dict[str, Any] = {}
        try:
            if body_bytes:
                parsed = json.loads(body_bytes)
                body = parsed if isinstance(parsed, dict) else {}
        except (json.JSONDecodeError, UnicodeDecodeError):
            pass

        # Record request source and endpoint
        headers = dict(request.headers)
        source = _classify_source(headers)
        inc_counter("cds_request_source_total", {"source": source})
        inc_counter("cds_endpoint_usage_total", {"endpoint": endpoint})

        # Extract collection_id from path
        collection_id = "unknown"
        if "/collections/" in path:
            parts = path.split("/collections/")
            if len(parts) > 1:
                collection_id = parts[1].split("/")[0][:40]

        # --- Endpoint-specific telemetry ---

        if endpoint == "search":
            self._record_search(body)

        elif endpoint == "retrieval":
            self._record_retrieval(body)

        elif endpoint in ("linear_probe", "refinement"):
            self._record_probe(body, endpoint)

        elif endpoint == "documents":
            inc_counter("cds_document_uploads_total", {"collection_id": collection_id})

        elif endpoint == "collections":
            inc_counter("cds_collection_ops_total", {"operation": "create"})

        elif endpoint == "bulk_ingest":
            inc_counter("cds_endpoint_usage_total", {"endpoint": "bulk_ingest"})

        # Execute the actual request and measure latency
        query_type = "n/a"
        if endpoint in ("search", "retrieval"):
            query_type = _extract_query_info(body)[1]

        start = time.perf_counter()
        try:
            response = await call_next(request)
            latency = time.perf_counter() - start

            inc_counter("cds_search_requests_total", {
                "endpoint": endpoint, "query_type": query_type,
                "collection_id": collection_id, "http_status": str(response.status_code),
            })
            observe_histogram("cds_search_latency_seconds", {"endpoint": endpoint}, latency)

            if response.status_code >= 400:
                inc_counter("cds_errors_total", {
                    "endpoint": endpoint, "error_type": f"http_{response.status_code}",
                })

            return response

        except Exception as exc:
            latency = time.perf_counter() - start
            observe_histogram("cds_search_latency_seconds", {"endpoint": endpoint}, latency)
            inc_counter("cds_search_requests_total", {
                "endpoint": endpoint, "query_type": query_type,
                "collection_id": collection_id, "http_status": "500",
            })
            inc_counter("cds_errors_total", {"endpoint": endpoint, "error_type": type(exc).__name__})
            raise

    # -----------------------------------------------------------------------
    # Endpoint-specific metric recording
    # -----------------------------------------------------------------------

    def _record_search(self, body: Dict[str, Any]) -> None:
        query_text, query_type = _extract_query_info(body)
        inc_counter("cds_query_terms_total", {"query_text": query_text, "query_type": query_type})

        top_k = body.get("top_k", 10)
        if isinstance(top_k, (int, float)):
            observe_histogram("cds_top_k_distribution", {}, top_k, buckets=(1, 5, 10, 20, 50, 100, 200, 500, 1000))

        _extract_filter_fields(body.get("filters"))
        _extract_search_params(body.get("search_params", {}))

        for feature, default in [("generate_asset_url", True), ("reconstruct", False)]:
            inc_counter("cds_feature_usage_total", {"feature": feature, "value": str(body.get(feature, default))})

        if body.get("clf"):
            inc_counter("cds_feature_usage_total", {"feature": "clf", "value": "True"})

    def _record_retrieval(self, body: Dict[str, Any]) -> None:
        query_text, query_type = _extract_query_info(body)
        inc_counter("cds_query_terms_total", {"query_text": query_text, "query_type": query_type})

        params = body.get("params", {})
        if isinstance(params, dict):
            nb = params.get("nb_neighbors", 10)
            if isinstance(nb, (int, float)):
                observe_histogram("cds_top_k_distribution", {}, nb, buckets=(1, 5, 10, 20, 50, 100, 200, 500, 1000))
            _extract_filter_fields(params.get("filters"))
            _extract_search_params(params.get("search_params", {}))
            inc_counter("cds_feature_usage_total", {"feature": "reconstruct", "value": str(params.get("reconstruct", False))})

        inc_counter("cds_feature_usage_total", {"feature": "generate_asset_url", "value": str(body.get("generate_asset_url", True))})
        inc_counter("cds_feature_usage_total", {"feature": "rerank", "value": str(body.get("rerank", True))})

        collections = body.get("collections", [])
        if isinstance(collections, (list, tuple)) and len(collections) > 1:
            inc_counter("cds_feature_usage_total", {"feature": "multi_collection", "value": str(len(collections))})

    def _record_probe(self, body: Dict[str, Any], endpoint: str) -> None:
        queries = body.get("grounding_queries", [])
        if queries:
            first = queries[0] if isinstance(queries[0], dict) else {}
            for qtype in ("text", "video", "embedding"):
                if qtype in first:
                    inc_counter("cds_query_terms_total", {
                        "query_text": str(first[qtype])[:80] if qtype == "text" else f"({qtype})",
                        "query_type": f"probe_{qtype}",
                    })
                    break

        for label_set in body.get("labels", []):
            if isinstance(label_set, dict):
                docs = label_set.get("labelled_documents", {})
                if isinstance(docs, dict):
                    true_count = sum(1 for v in docs.values() if v)
                    false_count = sum(1 for v in docs.values() if not v)
                    inc_counter("cds_label_count_total", {"endpoint": endpoint, "label_value": "positive"}, true_count)
                    inc_counter("cds_label_count_total", {"endpoint": endpoint, "label_value": "negative"}, false_count)

        if endpoint == "refinement":
            inc_counter("cds_model_type_total", {"model_type": str(body.get("model_type", "linear_probe"))})

        reg = body.get("regularization_strength")
        if reg is not None:
            inc_counter("cds_feature_usage_total", {"feature": "regularization_strength", "value": str(reg)})
