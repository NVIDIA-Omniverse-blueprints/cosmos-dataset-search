# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Clip identities for temporal-window search and labelled-vector lookup."""

import copy
from typing import Iterable, List

from haystack import Document


def clip_identity(document: Document) -> str:
    """Return the stable clip identity, including pre-canonical ingestion rows."""
    return str(
        document.meta.get("parent_clip_id")
        or document.meta.get("source_id")
        or document.id
    )


def clip_identity_filter(document_ids: Iterable[str]) -> dict:
    """Match stable clip IDs or previously returned physical window IDs."""
    ids = list(document_ids)
    if not ids:
        return {"field": "id", "operator": "in", "value": []}
    return {
        "operator": "OR",
        "conditions": [
            {"field": field, "operator": "==", "value": identity}
            for field in ("id", "meta.parent_clip_id", "meta.source_id")
            for identity in ids
        ],
    }


def resolve_annotation_clip_ids(
    document_store,
    index_name: str,
    ids: Iterable[str],
):
    """Resolve legacy window annotations, retaining their lookup aliases."""
    resolved = set(ids)
    if not resolved:
        return resolved
    for doc in document_store.filter_documents(
        collection_name=index_name,
        filters={"field": "id", "operator": "in", "value": sorted(resolved)},
    ):
        resolved.add(clip_identity(doc))
        if doc.meta.get("source_id"):
            resolved.add(str(doc.meta["source_id"]))
    return resolved


def clip_response_document(document: Document) -> Document:
    """Expose the clip ID while keeping the winning window available in metadata."""
    result = copy.copy(document)
    result.meta = dict(document.meta)
    result.meta["matched_window_id"] = document.id
    result.id = clip_identity(document)
    return result


def resolve_clip_labels(document_store, index_name: str, labels: dict) -> dict:
    """Canonicalize legacy label keys and reject contradictory clip supervision."""
    if not labels:
        return {}
    rows = document_store.filter_documents(
        collection_name=index_name, filters=clip_identity_filter(labels)
    )
    by_window = {doc.id: clip_identity(doc) for doc in rows}
    by_alias = {}
    for doc in rows:
        parent = clip_identity(doc)
        for alias in (parent, str(doc.meta.get("source_id", ""))):
            by_alias.setdefault(alias, set()).add(parent)

    resolved = {}
    for identity, label in labels.items():
        parents = (
            {by_window[identity]}
            if identity in by_window
            else by_alias.get(identity, {identity})
        )
        if len(parents) != 1:
            raise ValueError(f"Label identity {identity!r} refers to multiple clips.")
        parent = next(iter(parents))
        if parent in resolved and resolved[parent] != label:
            raise ValueError("The same clip has both positive and negative labels.")
        resolved[parent] = label
    return resolved


def labelled_clip_documents(
    documents: List[Document], requested_ids: Iterable[str]
) -> List[Document]:
    """Choose one real vector per label: whole clip, else lowest level/index.

    Training must not weight a clip by its window count. Prefer level 1 (the
    complete clip); custom recipes without level 1 use the first window of the
    smallest level. Legacy annotations naming a physical row still resolve.
    """
    requested_ids = list(requested_ids)
    requested = set(requested_ids)
    representatives = {}
    for doc in sorted(
        documents,
        key=lambda item: (
            int(item.meta.get("pyramid_level_windows", 1)),
            int(item.meta.get("window_index", 0)),
            item.id,
        ),
    ):
        if doc.embedding is None:
            continue
        keys = {doc.id, clip_identity(doc), str(doc.meta.get("source_id", ""))}
        for identity in keys & requested:
            if identity not in representatives:
                representative = copy.copy(doc)
                representative.id = identity
                representatives[identity] = representative
    return [representatives[key] for key in requested_ids if key in representatives]
