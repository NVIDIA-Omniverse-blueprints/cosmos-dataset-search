# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve caption identities before applying retrieval or metadata updates."""

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from haystack.dataclasses import Document
from src.haystack.components.milvus.filter_utils import LogicalFilterClause
from src.haystack.components.vector_store import backend_for_store

IDENTITY_FIELDS = (
    "id",
    "meta.clip_id",
    "meta.source_id",
    "meta.filename",
    "meta.video_id",
    "meta.parent_clip_id",
)
ALIAS_FIELDS = ("source_id", "filename", "video_id", "parent_clip_id")


def _identity(value: Any) -> Optional[str]:
    return str(value) if value is not None and str(value) else None


def _ordered_keys(document: Document) -> List[Optional[str]]:
    meta = document.meta or {}
    return [_identity(meta.get("clip_id")), str(document.id)] + [
        _identity(meta.get(field)) for field in ALIAS_FIELDS
    ]


def caption_identity_filter(
    ids: List[str],
    extra_filter: Any = None,
    *,
    fields: Tuple[str, ...] = IDENTITY_FIELDS,
) -> Any:
    """Use bounded equality clauses; legacy dynamic JSON IN can miss rows."""
    if not ids:
        return None
    identity = {
        "operator": "OR",
        "conditions": [
            {"field": field, "operator": "==", "value": value}
            for field in fields
            for value in ids
        ],
    }
    if isinstance(extra_filter, str):
        if extra_filter.strip():
            expression = LogicalFilterClause.parse(identity).convert_to_milvus()
            return f"({expression}) and ({extra_filter})"
    elif extra_filter:
        return {"operator": "AND", "conditions": [identity, extra_filter]}
    return identity


def resolve_caption_keys(
    documents: Iterable[Document],
    caption_ids: Iterable[str],
    *,
    allow_aliases: bool = True,
    resolved_ids: Optional[Set[str]] = None,
    duplicate_targets: Optional[Set[str]] = None,
) -> Dict[str, str]:
    """Prefer clip ID, then document ID, then an alias naming one distinct clip.

    Callers enabling aliases must supply all identity candidates from the
    collection, before TopK intersection or user filtering. Multiple embedding
    rows sharing a clip/source ID remain one clip for alias uniqueness.
    """
    documents = list(documents)
    by_clip = defaultdict(list)
    by_id = {}
    aliases = defaultdict(dict)
    for document in documents:
        meta = document.meta or {}
        by_id[str(document.id)] = document
        clip_id = _identity(meta.get("clip_id"))
        if clip_id is not None:
            by_clip[clip_id].append(document)
        for field in ALIAS_FIELDS:
            alias = _identity(meta.get(field))
            if alias is not None:
                aliases[alias][str(document.id)] = document

    selected: Dict[str, Tuple[int, str]] = {}
    for key in dict.fromkeys(str(value) for value in caption_ids):
        matches = by_clip.get(key, [])
        if not matches and key in by_id:
            matches = [by_id[key]]
        if not matches and allow_aliases:
            candidates = list(aliases.get(key, {}).values())
            clips = {
                _identity((doc.meta or {}).get("clip_id"))
                or _identity((doc.meta or {}).get("source_id"))
                or str(doc.id)
                for doc in candidates
            }
            if len(clips) == 1:
                matches = candidates
        if matches and resolved_ids is not None:
            resolved_ids.add(key)
        for document in matches:
            priority = _ordered_keys(document).index(key)
            previous = selected.get(str(document.id))
            if (
                previous is not None
                and previous[1] != key
                and duplicate_targets is not None
            ):
                duplicate_targets.add(str(document.id))
            if previous is None or priority < previous[0]:
                selected[str(document.id)] = (priority, key)
    return {document_id: key for document_id, (_, key) in selected.items()}


def fetch_caption_matches(
    store: Any,
    collection_name: str,
    caption_ids: Iterable[str],
    *,
    filters: Any = None,
    return_embedding: bool = False,
    output_fields: Optional[List[str]] = None,
    chunk_size: int = 500,
    consistency_level: Optional[str] = None,
    resolved_ids: Optional[Set[str]] = None,
    duplicate_targets: Optional[Set[str]] = None,
) -> Tuple[List[Document], Dict[str, str]]:
    """Fetch global candidates first, then filter the resolved document IDs."""
    ids = list(dict.fromkeys(str(value) for value in caption_ids))
    if not ids:
        return [], {}
    query_options: Dict[str, Any] = {"return_embedding": return_embedding}
    if backend_for_store(store) == "milvus":
        # Milvus 2.6.4 can optimize OR-ed equalities into string IN, whose
        # JSON-statistics path can omit matches (upstream milvus#45956).
        query_options["use_json_stats"] = False
        if consistency_level is not None:
            query_options["consistency_level"] = consistency_level
    if output_fields is not None:
        query_options["output_fields"] = output_fields
    candidates = {}
    for start in range(0, len(ids), chunk_size):
        for doc in store.filter_documents(
            collection_name=collection_name,
            filters=caption_identity_filter(ids[start : start + chunk_size]),
            **query_options,
        ):
            candidates[str(doc.id)] = doc
    matches = resolve_caption_keys(
        candidates.values(),
        ids,
        resolved_ids=resolved_ids,
        duplicate_targets=duplicate_targets,
    )
    selected = {doc_id: candidates[doc_id] for doc_id in matches}
    if filters and not (isinstance(filters, str) and not filters.strip()):
        filtered = {}
        document_ids = list(selected)
        for start in range(0, len(document_ids), chunk_size):
            predicate = caption_identity_filter(
                document_ids[start : start + chunk_size], filters, fields=("id",)
            )
            for doc in store.filter_documents(
                collection_name=collection_name, filters=predicate, **query_options
            ):
                if str(doc.id) in matches:
                    filtered[str(doc.id)] = doc
        selected = filtered
    return list(selected.values()), {doc_id: matches[doc_id] for doc_id in selected}
