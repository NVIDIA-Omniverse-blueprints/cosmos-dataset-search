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

"""Semantic caption retrieval using the deployment's caption vector store."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Dict, List, Optional, Set, Tuple

from haystack import component
from haystack.dataclasses import Document
from src.haystack.components.caption.caption_embedding_nim_client import (
    CaptionEmbeddingNIMClient,
)
from src.haystack.components.caption.caption_embedding_provenance import (
    caption_embedding_scope,
    embedding_provenance,
    require_embedding_provenance,
)
from src.haystack.components.caption.caption_identity import fetch_caption_matches
from src.haystack.components.milvus.document_store import ID_FIELD, VECTOR_FIELD
from src.haystack.components.score_fusion import (
    attach_caption_embed_score,
    score_for_rank,
)
from src.haystack.components.vector_store import (
    VectorDocumentStore,
    is_lance_document_store,
)
from src.visual_search.common.pyramidal_search import clip_identity

CAPTION_EMBED_SUFFIX = "_caption_emb"
DEFAULT_CAPTION_SEMANTIC_OVERFETCH = 5000
BASE_DOCUMENT_FETCH_CHUNK_SIZE = 500
BASE_DOCUMENT_OUTPUT_FIELDS = [
    "*",
    "clip_id",
    "source_id",
    "filename",
    "video_id",
    "$meta",
]


class CaptionSemanticRetrieverError(RuntimeError):
    """Base exception for semantic caption retriever failures."""


class CaptionEmbeddingsNotFoundError(CaptionSemanticRetrieverError):
    """Raised when a collection has no indexed semantic caption vectors."""


def companion_collection_name(collection_name: str) -> str:
    return f"{collection_name}{CAPTION_EMBED_SUFFIX}"


def _hit_payload(hit: Any) -> Dict[str, Any]:
    if isinstance(hit, Mapping):
        return dict(hit)
    try:
        return dict(hit)
    except (TypeError, ValueError):
        return {}


def _hit_clip_id(hit: Any) -> Optional[str]:
    hit_payload = _hit_payload(hit)

    entity = hit_payload.get("entity")
    if isinstance(entity, Mapping):
        value = entity.get("clip_id") or entity.get(ID_FIELD)
        if value:
            return str(value)

    value = hit_payload.get("clip_id") or hit_payload.get(ID_FIELD)
    if value:
        return str(value)
    return None


def _hit_score(hit: Any) -> Optional[float]:
    hit_payload = _hit_payload(hit)
    value = hit_payload.get("distance")
    if value is None:
        value = hit_payload.get("score")
    if value is None:
        value = getattr(hit, "distance", getattr(hit, "score", None))
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _caption_scores_by_clip_id(hits: List[Any]) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    for hit in hits:
        clip_id = _hit_clip_id(hit)
        score = _hit_score(hit)
        if clip_id is not None and score is not None and clip_id not in scores:
            scores[clip_id] = score
    return scores


def _caption_queries(
    caption_semantic_query: Optional[str],
    caption_semantic_extra_queries: Optional[List[str]],
) -> List[str]:
    queries = []
    seen = set()
    for query in [caption_semantic_query] + list(caption_semantic_extra_queries or []):
        normalized = str(query or "").strip()
        if not normalized:
            continue
        key = normalized.lower()
        if key in seen:
            continue
        seen.add(key)
        queries.append(normalized)
    return queries


def _merge_caption_hit_sets(
    hit_sets: List[List[Any]],
    *,
    metric_type: Optional[str],
) -> List[Dict[str, Any]]:
    """Union multiple caption ANN result sets, keeping the best score per clip."""
    by_clip_id: Dict[str, Tuple[Optional[float], Optional[float], int]] = {}
    order = 0
    for hits in hit_sets:
        for hit in hits:
            clip_id = _hit_clip_id(hit)
            if clip_id is None:
                continue
            raw_score = _hit_score(hit)
            rank_score = score_for_rank(raw_score, metric_type=metric_type)
            existing = by_clip_id.get(clip_id)
            if existing is None:
                by_clip_id[clip_id] = (raw_score, rank_score, order)
                order += 1
                continue
            _, existing_rank_score, existing_order = existing
            if existing_rank_score is None and rank_score is not None:
                by_clip_id[clip_id] = (raw_score, rank_score, existing_order)
            elif (
                existing_rank_score is not None
                and rank_score is not None
                and rank_score > existing_rank_score
            ):
                by_clip_id[clip_id] = (raw_score, rank_score, existing_order)

    ranked = sorted(
        by_clip_id.items(),
        key=lambda item: (
            item[1][1] is None,
            -(item[1][1] or 0.0),
            item[1][2],
        ),
    )
    return [
        (
            {"clip_id": clip_id, "score": raw_score}
            if raw_score is not None
            else {"clip_id": clip_id}
        )
        for clip_id, (raw_score, _, _) in ranked
    ]


def _matching_clip_ids(hits: List[Any]) -> Set[str]:
    return {clip_id for hit in hits if (clip_id := _hit_clip_id(hit)) is not None}


def _set_caption_score(
    document: Document,
    score: Optional[float],
    *,
    metric_type: Optional[str],
    preserve_scores: bool,
) -> None:
    rank_score = score_for_rank(score, metric_type=metric_type)
    if rank_score is None:
        return
    document.score = rank_score
    if preserve_scores:
        attach_caption_embed_score(document, score, metric_type=metric_type)


@component
class CaptionSemanticRetriever:
    """ANN search over caption embeddings.

    The component supports both SIL-style standalone caption embedding search
    and post-retrieval intersection with an existing candidate document set.
    """

    def __init__(
        self,
        *,
        document_store: VectorDocumentStore,
        embedding_client: Optional[CaptionEmbeddingNIMClient] = None,
    ) -> None:
        self._document_store = document_store
        self._embedding_client = embedding_client or CaptionEmbeddingNIMClient()

    @component.output_types(documents=List[Document])
    def run(
        self,
        documents: List[Document],
        collection_name: str,
        caption_semantic_query: Optional[str] = None,
        caption_semantic_extra_queries: Optional[List[str]] = None,
        top_k: int = DEFAULT_CAPTION_SEMANTIC_OVERFETCH,
        search_params: Optional[Dict[str, Any]] = None,
        preserve_scores: bool = True,
        filters: Optional[Any] = None,
        group_by_field: Optional[str] = None,
        collection_id: Optional[str] = None,
    ) -> Dict[str, List[Document]]:
        if not caption_semantic_query:
            return {"documents": documents}

        if not documents:
            return {"documents": []}

        hits = self._search_caption_hits(
            collection_name=collection_name,
            caption_semantic_query=caption_semantic_query,
            caption_semantic_extra_queries=caption_semantic_extra_queries,
            top_k=top_k,
            search_params=search_params,
            filters=filters,
            group_by_field=group_by_field,
            collection_id=collection_id,
        )
        matching_clip_ids = _matching_clip_ids(hits)
        if not matching_clip_ids:
            return {"documents": []}

        caption_scores_by_clip_id = _caption_scores_by_clip_id(hits)
        if is_lance_document_store(self._document_store):
            # Use the persisted binding, not visible metadata aliases: a later
            # visual row may share a clip ID without having a caption vector.
            matched_keys = {
                str(document.id): clip_id
                for document, clip_id in self._document_store.filter_caption_documents(
                    collection_name,
                    list(matching_clip_ids),
                    include_caption_identity=True,
                )
            }
        else:
            _, matched_keys = fetch_caption_matches(
                self._document_store,
                collection_name,
                matching_clip_ids,
                output_fields=BASE_DOCUMENT_OUTPUT_FIELDS,
                chunk_size=BASE_DOCUMENT_FETCH_CHUNK_SIZE,
            )
        filtered_documents = []
        for document in documents:
            if str(document.id) not in matched_keys:
                continue
            _set_caption_score(
                document,
                caption_scores_by_clip_id.get(matched_keys[str(document.id)]),
                metric_type=self._document_store.metric_type,
                preserve_scores=preserve_scores,
            )
            filtered_documents.append(document)

        return {"documents": filtered_documents}

    def search(
        self,
        collection_name: str,
        caption_semantic_query: Optional[str] = None,
        caption_semantic_extra_queries: Optional[List[str]] = None,
        top_k: int = DEFAULT_CAPTION_SEMANTIC_OVERFETCH,
        search_params: Optional[Dict[str, Any]] = None,
        filters: Optional[Any] = None,
        preserve_scores: bool = True,
        return_embedding: bool = False,
        group_by_field: Optional[str] = None,
        collection_id: Optional[str] = None,
    ) -> Dict[str, List[Document]]:
        if not caption_semantic_query:
            return {"documents": []}

        hits = self._search_caption_hits(
            collection_name=collection_name,
            caption_semantic_query=caption_semantic_query,
            caption_semantic_extra_queries=caption_semantic_extra_queries,
            top_k=top_k,
            search_params=search_params,
            filters=filters,
            group_by_field=group_by_field,
            collection_id=collection_id,
        )
        caption_scores_by_clip_id = _caption_scores_by_clip_id(hits)
        if not caption_scores_by_clip_id:
            return {"documents": []}

        if is_lance_document_store(self._document_store):
            # Caption hits name the binding stored beside each caption vector.
            # Fetch only those bound rows, preserving the independent visual vector.
            clip_ids = list(caption_scores_by_clip_id)
            documents_by_id = {}
            matched_keys = {}
            for start in range(0, len(clip_ids), BASE_DOCUMENT_FETCH_CHUNK_SIZE):
                bound_documents = self._document_store.filter_caption_documents(
                    collection_name,
                    clip_ids[start : start + BASE_DOCUMENT_FETCH_CHUNK_SIZE],
                    filters=filters,
                    return_embedding=return_embedding,
                    include_caption_identity=True,
                )
                for document, clip_id in bound_documents:
                    documents_by_id[str(document.id)] = document
                    matched_keys[str(document.id)] = clip_id
            documents = list(documents_by_id.values())
        else:
            documents, matched_keys = fetch_caption_matches(
                self._document_store,
                collection_name,
                caption_scores_by_clip_id,
                filters=filters,
                return_embedding=return_embedding,
                output_fields=BASE_DOCUMENT_OUTPUT_FIELDS,
                chunk_size=BASE_DOCUMENT_FETCH_CHUNK_SIZE,
            )
        ranks = {key: rank for rank, key in enumerate(caption_scores_by_clip_id)}
        ranked_documents = sorted(
            documents, key=lambda doc: ranks[matched_keys[str(doc.id)]]
        )
        for document in ranked_documents:
            _set_caption_score(
                document,
                caption_scores_by_clip_id.get(matched_keys[str(document.id)]),
                metric_type=self._document_store.metric_type,
                preserve_scores=preserve_scores,
            )
        return {"documents": ranked_documents}

    def _search_caption_hits(
        self,
        *,
        collection_name: str,
        caption_semantic_query: str,
        caption_semantic_extra_queries: Optional[List[str]],
        top_k: int,
        search_params: Optional[Dict[str, Any]],
        filters: Optional[Any] = None,
        group_by_field: Optional[str] = None,
        collection_id: Optional[str] = None,
    ) -> List[Any]:
        companion_name = companion_collection_name(collection_name)
        client = self._document_store.client
        is_lance = is_lance_document_store(self._document_store)
        has_captions = (
            self._document_store.has_caption_embeddings(collection_name)
            if is_lance
            else companion_name in client.list_collections()
        )
        if not has_captions:
            raise CaptionEmbeddingsNotFoundError(
                "No caption embeddings indexed for this collection. Upload captions first."
            )

        with caption_embedding_scope(collection_id or collection_name) as locked:
            # Recheck existence under the lock: a delete may have completed
            # while this request was waiting for an in-flight upload.
            has_captions = (
                self._document_store.has_caption_embeddings(collection_name)
                if is_lance
                else companion_name in client.list_collections()
            )
            if not has_captions:
                raise CaptionEmbeddingsNotFoundError(
                    "No caption embeddings indexed for this collection. Upload captions first."
                )
            require_embedding_provenance(
                locked,
                embedding_provenance(self._embedding_client, self._document_store),
                has_embeddings=True,
            )
            queries = _caption_queries(
                caption_semantic_query, caption_semantic_extra_queries
            )
            if not queries:
                return []

            embed_queries = getattr(self._embedding_client, "embed_queries", None)
            if embed_queries is None:
                embed_queries = self._embedding_client.embed_texts
            query_embeddings = embed_queries(queries)
            # A lost PostgreSQL session releases its advisory lock. Do not
            # continue to ANN if inference outlived that session or binding.
            require_embedding_provenance(
                locked,
                embedding_provenance(self._embedding_client, self._document_store),
                has_embeddings=True,
            )
            if is_lance:
                # Caption vectors share the base table, with independent dimensions
                # and exact search. Prefilter before selecting distinct clip hits;
                # repeated visual rows must not consume the clip candidate budget.
                results = self._document_store.search_caption_embeddings(
                    collection_name, query_embeddings, top_k, filters=filters
                )
            elif filters:
                results = [
                    self._filtered_milvus_hits(
                        collection_name,
                        embedding,
                        top_k,
                        search_params,
                        filters,
                        group_by_field=group_by_field,
                    )
                    for embedding in query_embeddings
                ]
            else:
                results = client.search(
                    collection_name=companion_name,
                    data=query_embeddings,
                    anns_field=VECTOR_FIELD,
                    output_fields=[ID_FIELD, "clip_id"],
                    search_params={
                        "metric_type": self._document_store.metric_type,
                        "params": search_params or {},
                    },
                    limit=top_k,
                    using=self._document_store.using_alias,
                )
            if not results:
                return []
            if len(queries) == 1:
                return results[0] if results else []
            return _merge_caption_hit_sets(
                results,
                metric_type=self._document_store.metric_type,
            )

    def _filtered_milvus_hits(
        self,
        collection_name,
        embedding,
        top_k,
        search_params,
        filters,
        group_by_field=None,
    ):
        """Count distinct eligible results, grouping pyramidal windows by parent.

        Metadata and annotation filters belong to the base collection, not the
        companion caption schema. Walk ANN results until enough eligible result identities
        survive, rather than guessing an overfetch multiplier. Multiple temporal
        windows count once when the caller groups results by parent clip. Identity matching
        still resolves global clip/document/alias precedence before filtering.
        """
        if top_k <= 0:
            return []
        iterator = self._document_store.client.search_iterator(
            collection_name=companion_collection_name(collection_name),
            data=[embedding],
            anns_field=VECTOR_FIELD,
            output_fields=[ID_FIELD, "clip_id"],
            search_params={
                "metric_type": self._document_store.metric_type,
                "params": search_params or {},
            },
            batch_size=BASE_DOCUMENT_FETCH_CHUNK_SIZE,
            limit=-1,
            using=self._document_store.using_alias,
        )
        accepted = []
        seen_clip_ids = set()
        seen_result_ids = set()
        try:
            while len(seen_result_ids) < top_k:
                batch = iterator.next()
                if not batch:
                    break
                documents, matched_keys = fetch_caption_matches(
                    self._document_store,
                    collection_name,
                    _matching_clip_ids(batch),
                    filters=filters,
                    output_fields=BASE_DOCUMENT_OUTPUT_FIELDS,
                    chunk_size=BASE_DOCUMENT_FETCH_CHUNK_SIZE,
                )
                result_ids_by_clip = {}
                for document in documents:
                    clip_id = matched_keys[str(document.id)]
                    if group_by_field == "parent_clip_id":
                        identity = clip_identity(document)
                    else:
                        identity = (
                            document.meta.get(group_by_field)
                            if group_by_field
                            else None
                        ) or document.id
                    result_ids_by_clip.setdefault(clip_id, set()).add(identity)
                for hit in batch:
                    clip_id = _hit_clip_id(hit)
                    result_ids = result_ids_by_clip.get(clip_id)
                    if not result_ids or clip_id in seen_clip_ids:
                        continue
                    if len(seen_result_ids) >= top_k and not result_ids.issubset(
                        seen_result_ids
                    ):
                        continue
                    # Finish this page for already-selected results, retaining
                    # later canonical identities for final precedence. Aliases
                    # cannot fill the quota twice; internal hits may exceed top_k.
                    accepted.append(hit)
                    seen_clip_ids.add(clip_id)
                    seen_result_ids.update(result_ids)
        finally:
            iterator.close()
        return accepted
