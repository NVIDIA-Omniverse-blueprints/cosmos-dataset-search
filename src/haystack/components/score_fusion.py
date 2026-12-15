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

"""Score preservation and reciprocal-rank fusion helpers."""

from __future__ import annotations

import math
from typing import Iterable, List, Optional, Tuple

from haystack.dataclasses import Document

SEMANTIC_TEXT_SCORE_META = "_semantic_text_score"
CAMERA_WEIGHTED_SCORE_META = "_camera_weighted_score"
CAPTION_EMBED_SCORE_META = "_caption_embed_score"
CAPTION_KEYWORD_SCORE_META = "caption_score"
RRF_SCORE_META = "_rrf_score"
PRIMARY_SCORE_META = "_primary_score"
PRIMARY_SCORE_FIELD_META = "_primary_score_field"
CLASSIFIER_SCORE_META = "classifier_score"

DEFAULT_RRF_K = 60
DEFAULT_RRF_SCORE_FIELDS = (
    CLASSIFIER_SCORE_META,
    CAPTION_EMBED_SCORE_META,
    CAPTION_KEYWORD_SCORE_META,
    SEMANTIC_TEXT_SCORE_META,
)
DEFAULT_PRIMARY_SCORE_FIELDS = (
    CLASSIFIER_SCORE_META,
    CAPTION_EMBED_SCORE_META,
    SEMANTIC_TEXT_SCORE_META,
)
LOWER_IS_BETTER_METRICS = {"L2", "HAMMING", "JACCARD"}


def attach_semantic_text_scores(
    documents: Iterable[Document],
    *,
    metric_type: Optional[str] = None,
) -> None:
    """Preserve each document's current vector/text score for downstream fusion."""
    for document in documents:
        score = score_for_rank(document.score, metric_type=metric_type)
        if score is not None:
            _meta(document)[SEMANTIC_TEXT_SCORE_META] = score


def attach_caption_embed_score(
    document: Document,
    score: Optional[float],
    *,
    metric_type: Optional[str] = None,
) -> None:
    """Attach a semantic-caption ANN score without overwriting document.score."""
    parsed = score_for_rank(score, metric_type=metric_type)
    if parsed is not None:
        _meta(document)[CAPTION_EMBED_SCORE_META] = parsed


def score_for_rank(
    score: object,
    *,
    metric_type: Optional[str] = None,
) -> Optional[float]:
    """Return a higher-is-better score suitable for rank-based fusion."""
    parsed = _coerce_score(score)
    if parsed is None:
        return None
    if metric_type and str(metric_type).upper() in LOWER_IS_BETTER_METRICS:
        return -parsed
    return parsed


def rrf_rank_documents(
    documents: List[Document],
    *,
    k: int = DEFAULT_RRF_K,
    score_fields: Tuple[str, ...] = DEFAULT_RRF_SCORE_FIELDS,
) -> List[Document]:
    """Fuse active per-signal ranks with reciprocal-rank fusion.

    RRF ranks documents independently within each active score field, then sums
    ``1 / (k + rank + 1)`` for each signal. Scores do not need to be normalized
    across modalities because only the per-modality rank order is used.
    """
    if not documents:
        return []

    score_fields = _camera_score_fields(documents, score_fields)

    fused_scores = {id(document): 0.0 for document in documents}
    original_order = {id(document): index for index, document in enumerate(documents)}

    ranked_by_field = [
        _ranked_documents_for_field(documents, field) for field in score_fields
    ]
    active_rankings = [ranked for ranked in ranked_by_field if ranked]
    if not active_rankings:
        return documents

    for ranked in active_rankings:
        for rank, document in enumerate(ranked):
            fused_scores[id(document)] += 1.0 / (k + rank + 1)

    for document in documents:
        fused_score = fused_scores[id(document)]
        _meta(document)[RRF_SCORE_META] = fused_score
        document.score = fused_score

    return sorted(
        documents,
        key=lambda document: (
            -fused_scores[id(document)],
            original_order[id(document)],
        ),
    )


def primary_score_rank_documents(
    documents: List[Document],
    *,
    score_fields: Tuple[str, ...] = DEFAULT_PRIMARY_SCORE_FIELDS,
) -> List[Document]:
    """Rank by the first available score in a fixed priority order.

    This mirrors the data_exploration/SIL primary-score path: choose the
    highest-priority active score field, then sort documents by that field.
    """
    if not documents:
        return []

    score_fields = _camera_score_fields(documents, score_fields)

    active_field = _active_primary_score_field(documents, score_fields)
    if active_field is None:
        return documents

    scored = []
    unscored = []
    for index, document in enumerate(documents):
        score = _field_score(document, active_field)
        if score is None:
            unscored.append((index, document))
            continue
        _meta(document)[PRIMARY_SCORE_META] = score
        _meta(document)[PRIMARY_SCORE_FIELD_META] = active_field
        document.score = score
        scored.append((score, index, document))

    ranked = [
        document
        for _, _, document in sorted(scored, key=lambda item: (-item[0], item[1]))
    ]
    ranked.extend(document for _, document in unscored)
    return ranked


def _camera_score_fields(
    documents: List[Document], score_fields: Tuple[str, ...]
) -> Tuple[str, ...]:
    """Use the adjusted vector signal once while preserving its raw value."""
    if any(
        _coerce_score((document.meta or {}).get(CAMERA_WEIGHTED_SCORE_META)) is not None
        and _coerce_score((document.meta or {}).get(SEMANTIC_TEXT_SCORE_META)) is not None
        for document in documents
    ):
        return tuple(
            CAMERA_WEIGHTED_SCORE_META if field == SEMANTIC_TEXT_SCORE_META else field
            for field in score_fields
        )
    return score_fields


def _ranked_documents_for_field(
    documents: List[Document], field: str
) -> List[Document]:
    scored = []
    for index, document in enumerate(documents):
        score = _field_score(document, field)
        if score is not None:
            scored.append((score, index, document))
    return [
        document
        for _, _, document in sorted(scored, key=lambda item: (-item[0], item[1]))
    ]


def _active_primary_score_field(
    documents: List[Document], score_fields: Tuple[str, ...]
) -> Optional[str]:
    for field in score_fields:
        for document in documents:
            score = _field_score(document, field)
            if score is not None:
                return field
    return None


def _field_score(document: Document, field: str) -> Optional[float]:
    metadata = document.meta or {}
    if field == CAMERA_WEIGHTED_SCORE_META and _coerce_score(metadata.get(SEMANTIC_TEXT_SCORE_META)) is None:
        # A caption-only hit has no vector rank, even if clip grouping adjusted
        # its display score. Do not count the caption hit in both modalities.
        return None
    return _coerce_score(metadata.get(field))


def _meta(document: Document) -> dict:
    if document.meta is None:
        document.meta = {}
    return document.meta


def _coerce_score(value: object) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    return score if math.isfinite(score) else None
