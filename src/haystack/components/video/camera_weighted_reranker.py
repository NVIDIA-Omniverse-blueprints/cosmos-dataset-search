# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Camera-weighted reranker for multi-camera search results.

Takes raw Milvus search results (multiple rows per clip, one per camera view)
and collapses them to one result per clip using LLM-predicted camera weights.

Scoring formula per clip::

    clip_score = max( raw_score_i * (1 + weight_i) )   for each camera i

This component applies soft boosts to the supplied candidates. The search
route applies the collection's relevant-view policy before retrieval, so
unobservable cameras cannot crowd relevant views out of the candidate pool.

When all weights are 0.0 (e.g. LLM unavailable), this degenerates to
plain ``max(raw_score)`` per clip -- equivalent to Milvus group_by.
"""

import logging
from typing import Dict, List, Optional

from haystack import Document
from src.haystack.components.score_fusion import CAMERA_WEIGHTED_SCORE_META

logger = logging.getLogger(__name__)


def rerank_multicam(
    documents: List[Document],
    camera_weights: Dict[str, float],
    top_k: Optional[int] = None,
) -> List[Document]:
    """Rerank multi-camera search results using camera relevance weights.

    Parameters
    ----------
    documents:
        Raw results from Milvus (no group_by). Each document has
        ``meta["clip_id"]`` and ``meta["camera_view"]``.
    camera_weights:
        Mapping of camera_view -> float weight from CameraAdvisor.
        Missing cameras are treated as weight 0.0.
    top_k:
        Max results to return. ``None`` means return all clips.

    Returns
    -------
    List of Documents, one per clip (the best-scoring camera view after
    weighting), sorted by weighted score descending.
    """
    if not documents:
        return []

    # Group documents by clip_id, keeping the best-scoring camera per clip
    clip_best: Dict[str, tuple] = {}  # clip_id -> (weighted_score, Document)

    for doc in documents:
        clip_id = doc.meta.get("clip_id", doc.id)
        camera_view = doc.meta.get("camera_view", "")
        raw_score = doc.score if doc.score is not None else 0.0

        weight = camera_weights.get(camera_view, 0.0)
        weighted_score = raw_score * (1.0 + weight)

        if clip_id not in clip_best or weighted_score > clip_best[clip_id][0]:
            # Attach the weighted score to the document for transparency
            doc.score = weighted_score
            doc.meta["raw_score"] = raw_score
            doc.meta["camera_weight"] = weight
            doc.meta[CAMERA_WEIGHTED_SCORE_META] = weighted_score
            clip_best[clip_id] = (weighted_score, doc)

    # Sort by weighted score descending
    ranked = sorted(clip_best.values(), key=lambda x: x[0], reverse=True)

    results = [doc for _, doc in ranked]
    if top_k is not None:
        results = results[:top_k]

    logger.info(
        "CameraWeightedReranker: %d raw docs -> %d unique clips -> %d returned",
        len(documents),
        len(clip_best),
        len(results),
    )
    return results
