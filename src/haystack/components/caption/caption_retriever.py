# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent caption BM25 retriever + caption/vector fusion.

Symmetric counterpart to the vector retriever: it runs a BM25 full-text search
over captions (Postgres), takes the top-ranked ids, and fetches matching
documents from Milvus by primary id or external identity metadata. The returned
documents have the same shape as vector-search documents (annotated with
``caption_score``), so a caller can directly intersect or RRF-fuse the two ranked
TopK lists.

This lives here (not in the search API) so caption retrieval is a reusable
component rather than logic scattered in ``search.py``. The Milvus and caption
stores are injected at ``run`` time to keep the component decoupled.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from haystack import component
from haystack.dataclasses import Document
from src.haystack.components.caption.caption_identity import (
    fetch_caption_matches,
    resolve_caption_keys,
)
from src.haystack.components.score_fusion import (
    CAPTION_EMBED_SCORE_META,
    CAPTION_KEYWORD_SCORE_META,
    CLASSIFIER_SCORE_META,
    SEMANTIC_TEXT_SCORE_META,
)
from src.visual_search.common.pyramidal_search import clip_identity
from src.visual_search.common.rank_fusion import reciprocal_rank_fusion

logger = logging.getLogger(__name__)

_SCORE_META_FIELDS = {
    CAPTION_EMBED_SCORE_META,
    CAPTION_KEYWORD_SCORE_META,
    CLASSIFIER_SCORE_META,
    SEMANTIC_TEXT_SCORE_META,
}


@component
class CaptionBM25Retriever:
    """Retrieve TopK documents ranked by caption BM25 relevance.

    Pipeline: caption_query (+ extra queries) -> BM25 over captions -> top clip ids
    -> fetch those docs from Milvus by id or metadata identity aliases
       (bounded, never a full-collection scan)
    -> annotate ``caption_score`` -> sort by BM25 -> top_k.
    """

    @component.output_types(documents=List[Document])
    def run(
        self,
        caption_store: Any,
        milvus_store: Any,
        index_name: str,
        caption_query: str,
        caption_extra_queries: Optional[List[str]] = None,
        top_k: int = 200,
        filters: Any = None,
        group_by_field: Optional[str] = None,
        return_embedding: bool = False,
    ) -> Dict[str, List[Document]]:
        if not caption_query or caption_store is None or milvus_store is None:
            return {"documents": []}

        queries = list(
            dict.fromkeys([caption_query] + list(caption_extra_queries or []))
        )
        try:
            id_to_score: Dict[str, float] = caption_store.multi_search_scored(queries)
        except Exception:
            logger.exception("CaptionBM25Retriever: BM25 scoring failed")
            return {"documents": []}
        if not id_to_score:
            return {"documents": []}

        # Keep headroom over top_k for the id/metadata identity mapping.
        ranked_ids = [
            cid
            for cid, _ in sorted(
                id_to_score.items(), key=lambda kv: kv[1], reverse=True
            )
        ]
        # Filters can reject every document in the usual headroom. Resolve the
        # bounded FTS match set before the TopK cut so excluded documents do not
        # consume the candidate budget. Fetches remain chunked identity lookups.
        wanted = ranked_ids if filters else ranked_ids[: max(top_k, 1) * 3]
        try:
            docs, matched_keys = fetch_caption_matches(
                milvus_store,
                index_name,
                wanted,
                filters=filters,
                return_embedding=return_embedding,
            )
        except Exception:
            logger.exception("CaptionBM25Retriever: fetch by id failed")
            return {"documents": []}

        scored: List[Document] = []
        for doc in docs:
            key = matched_keys.get(str(doc.id))
            if key is not None:
                score = id_to_score[key]
                doc.meta["caption_score"] = score
                # Intentional: caption-only / intersection results have no vector
                # score, so surface BM25 as doc.score for the UI (which reads
                # `score`). meta["caption_score"] keeps the canonical value.
                # TODO: move this to the response layer (fall back to
                # caption_score when score is None) so this component stops
                # mutating doc.score; needs a matching UI read of caption_score.
                doc.score = score
                scored.append(doc)
        scored.sort(key=lambda d: d.meta.get("caption_score") or 0.0, reverse=True)
        if group_by_field:
            scored = union_ranked_documents(scored, group_by_field=group_by_field)
        return {"documents": scored[:top_k]}


def bm25_scores(
    caption_store: Any,
    caption_query: str,
    caption_extra_queries: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Full BM25 match set: {clip_id: score} for caption_query (+ extra queries).

    This is the MEMBERSHIP set used by intersection - every clip whose caption
    matches the keyword (up to the store's per-query limit), not just the top-K.
    """
    if not caption_query or caption_store is None:
        return {}
    queries = list(dict.fromkeys([caption_query] + list(caption_extra_queries or [])))
    try:
        return caption_store.multi_search_scored(queries)
    except Exception:
        logger.exception("bm25_scores: caption BM25 scoring failed")
        return {}


def intersect_vector_caption(
    *,
    vector_docs: List[Document],
    id_to_score: Dict[str, float],
    top_k: int,
    milvus_store: Any = None,
    index_name: Optional[str] = None,
) -> List[Document]:
    """Keep vector docs whose caption matches the keyword (membership in the FULL
    BM25 set), annotated with caption_score, then rank by caption relevance.

    This is the intersection: vector results that ALSO match the caption query.
    Ranked by caption_score (BM25) descending so the strongest keyword matches
    lead - BM25 is bag-of-words, so a weak scattered-token match should not
    outrank a true phrase match just because it ranked higher for the vector
    query. May return fewer than top_k.
    """
    if not id_to_score:
        return []
    if milvus_store is not None and index_name is not None:
        _, matched_keys = fetch_caption_matches(milvus_store, index_name, id_to_score)
    else:
        # Without collection context, only exact identities are safe.
        matched_keys = resolve_caption_keys(
            vector_docs, id_to_score, allow_aliases=False
        )
    out: List[Document] = []
    for doc in vector_docs:
        key = matched_keys.get(str(doc.id))
        if key is not None:
            doc.meta["caption_score"] = id_to_score[key]
            out.append(doc)
    out.sort(key=lambda d: d.meta.get("caption_score") or 0.0, reverse=True)
    return out[:top_k]


def union_ranked_documents(
    *ranked_lists: List[Document], group_by_field: Optional[str] = None
) -> List[Document]:
    """Merge candidates by row or metadata identity, preserving strongest scores.

    Grouping keeps the first representative window and its physical ID so
    downstream caption joins still address stored rows.
    """
    docs_by_id: Dict[str, Document] = {}
    ordered_ids: List[str] = []

    for documents in ranked_lists:
        for doc in documents:
            if group_by_field == "parent_clip_id":
                identity = clip_identity(doc)
            else:
                identity = (
                    doc.meta.get(group_by_field) if group_by_field else None
                ) or doc.id
            if identity not in docs_by_id:
                if doc.meta is None:
                    doc.meta = {}
                docs_by_id[identity] = doc
                ordered_ids.append(identity)
                continue

            existing = docs_by_id[identity]
            if existing.meta is None:
                existing.meta = {}
            for key, value in (doc.meta or {}).items():
                if value is None:
                    continue
                if key in _SCORE_META_FIELDS and key in existing.meta:
                    try:
                        existing.meta[key] = max(
                            float(existing.meta[key]), float(value)
                        )
                    except (TypeError, ValueError):
                        existing.meta[key] = value
                elif key not in existing.meta or existing.meta[key] is None:
                    existing.meta[key] = value

    return [docs_by_id[doc_id] for doc_id in ordered_ids]


def rrf_vector_caption(
    *,
    vector_docs: List[Document],
    caption_docs: List[Document],
    top_k: int,
    rrf_k: int = 60,
) -> List[Document]:
    """Union + Reciprocal Rank Fusion of a vector TopK list and a caption TopK
    list. Docs found by both rank higher; returns up to top_k.
    """
    caption_score_by_id = {d.id: d.meta.get("caption_score") for d in caption_docs}
    docs_by_id: Dict[str, Document] = {doc.id: doc for doc in vector_docs}
    for doc in caption_docs:
        docs_by_id.setdefault(doc.id, doc)
    for doc_id, score in caption_score_by_id.items():
        if doc_id in docs_by_id and score is not None:
            docs_by_id[doc_id].meta["caption_score"] = score

    vector_ranked = [doc.id for doc in vector_docs]
    caption_ranked = [doc.id for doc in caption_docs]
    rrf = reciprocal_rank_fusion([vector_ranked, caption_ranked], k=rrf_k)
    fused = sorted(docs_by_id.values(), key=lambda d: rrf.get(d.id, 0.0), reverse=True)
    for doc in fused:
        doc.meta["rrf_score"] = rrf.get(doc.id, 0.0)
    return fused[:top_k]
