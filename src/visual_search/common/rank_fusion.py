# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rank-based fusion utilities for hybrid search (dependency-free)."""

from __future__ import annotations

from typing import Dict, Iterable, List


def reciprocal_rank_fusion(ranked_lists: Iterable[List[str]], k: int = 60) -> Dict[str, float]:
    """Reciprocal Rank Fusion over ranked lists of keys (higher score = better).

    ``rrf(key) = sum over lists of 1 / (k + rank)`` with 1-based rank. Keys that
    appear in multiple lists accumulate contributions, so documents found by more
    than one retriever are ranked higher. Rank-based, so it needs no score
    normalization across incompatible scales (e.g. cosine vs BM25).
    """

    scores: Dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, key in enumerate(ranked, start=1):
            if key is None:
                continue
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return scores
