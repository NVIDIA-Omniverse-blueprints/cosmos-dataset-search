# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Two-branch adaptive retrieval without dataset or provider dependencies.

Adapters own generation settings, media access, model requests, persistent caches
and terminal-call reconciliation. This module never retries an adapter call.
"""

from copy import deepcopy
from dataclasses import dataclass
from numbers import Real
from typing import Callable, Mapping, Sequence

from .adaptive_search import (
    Protocol,
    _score_value,
    final_order,
    weighted_rrf_scores,
    search,
)

DEFAULT_PROTOCOL = Protocol()

ScoreStage = Callable[[str, Sequence[str]], Mapping[str, Real]]


def canonical_media(descriptor):
    """Keep only media identity and ranges, excluding presentation metadata."""
    result = {key: descriptor[key] for key in ("uri", "storage_secrets", "mime_type")}
    for key in ("byte_offset", "byte_size"):
        if key in descriptor:
            result[key] = descriptor[key]
    return result


@dataclass(frozen=True)
class RetrievalBranches:
    """Saved candidate IDs from raw text and its single generated video."""

    raw_query: str
    text: tuple[str, ...]
    video: tuple[str, ...]
    protocol: Protocol = DEFAULT_PROTOCOL


def _query(raw_query):
    """Require a nonempty query without trimming or otherwise rewriting it."""
    if not isinstance(raw_query, str) or not raw_query.strip():
        raise ValueError("A nonempty raw query is required")


def _candidates(ids, depth):
    """Freeze a branch containing exactly the configured number of unique IDs."""
    if isinstance(ids, (str, bytes)):
        raise ValueError("A branch must contain candidate IDs")
    ids = tuple(ids)
    if len(ids) != depth or any(not isinstance(i, str) or not i for i in ids):
        raise ValueError(f"Each branch must contain {depth} nonempty candidate IDs")
    if len(set(ids)) != depth:
        raise ValueError(f"Each branch must contain {depth} unique candidate IDs")
    return ids


def prepare_branches(
    raw_query,
    *,
    retrieve_text,
    generate_video,
    retrieve_video,
    protocol: Protocol = DEFAULT_PROTOCOL,
):
    """Call each retrieval once and generate exactly one video.

    Retrieval adapters accept ``(query_or_video, top_k=protocol.depth)`` and return ordered
    candidate IDs. ``generate_video(raw_query)`` returns an opaque video handle.
    It must generate one video from this query with the caller's frozen settings,
    without quality selection. A fixed generation prefix belongs in that adapter;
    the raw text query passed here is never rewritten.

    Persist this result and the generation receipt outside this function before
    scoring. Reinvoking preparation would call the adapters again; idempotency and
    reconciliation of pending requests must be enforced by the caller.
    """
    _query(raw_query)
    text = _candidates(retrieve_text(raw_query, top_k=protocol.depth), protocol.depth)
    video_handle = generate_video(raw_query)
    video = _candidates(
        retrieve_video(video_handle, top_k=protocol.depth), protocol.depth
    )
    return RetrievalBranches(raw_query, text, video, protocol)


def rank_branches(
    branches: RetrievalBranches,
    *,
    rerank: ScoreStage,
    judge: ScoreStage,
    on_text_ranking=lambda ranking: None,
    emit=lambda trial: None,
    on_final_judging=lambda: None,
):
    """Search saved branches using their frozen protocol and final tie-break.

    Each scoring adapter receives the unchanged query and only the IDs it has
    not scored in this invocation. Real scalar outputs are normalized to finite
    Python floats; booleans are rejected. Judge scores must lie in [0, 1].
    The judge adapter must not receive reranker scores or verdicts. Adapters may
    share raw visual observations but must keep their judgments separate.

    ``on_text_ranking`` receives an immutable plain text ranking before the first
    judge call. The caller can persist this control even if adaptive scoring
    fails. ``emit`` receives trial snapshots for recording; neither callback can
    mutate search state. No generation/retrieval callback is available here.
    """
    _query(branches.raw_query)
    protocol = branches.protocol
    text = _candidates(branches.text, protocol.depth)
    video = _candidates(branches.video, protocol.depth)
    reranked, judged = {}, {}

    def score(stage, cache, ids, *, independent=False):
        """Validate and cache one normalized score per unseen candidate ID."""
        missing = [i for i in ids if i not in cache]
        if missing:
            values = dict(stage(branches.raw_query, tuple(missing)))
            if set(values) != set(missing):
                raise ValueError(
                    "Scoring response must cover exactly the requested IDs"
                )
            normalized = {
                i: _score_value(value, independent=independent)
                for i, value in values.items()
            }
            cache.update(normalized)
        return {i: cache[i] for i in ids}

    text_pool = text[: protocol.pool_size]
    score(rerank, reranked, text_pool)
    plain_text = tuple(sorted(text_pool, key=lambda i: (-reranked[i], i)))
    on_text_ranking(plain_text)

    result = search(
        text,
        video,
        lambda ids: score(rerank, reranked, ids),
        lambda ids: score(judge, judged, ids, independent=True),
        protocol,
        emit=lambda trial: emit(deepcopy(trial)),
    )
    # The search and winner are frozen before any final-only judgments.
    selected = result["best"]["ranking"]
    final_ids = selected[: protocol.judge_final]
    missing = [clip for clip in final_ids if clip not in judged]
    if len(judged) + len(missing) > protocol.max_unique_judged:
        raise ValueError("Insufficient budget for complete final judging")
    on_final_judging()
    score(judge, judged, final_ids, independent=True)
    rrf = weighted_rrf_scores(text, video, result["best"]["video_weight"], protocol)
    result["adaptive_ranking"] = final_order(
        selected, reranked, judged, rrf, protocol.judge_final
    )
    result["final_judging"] = {
        "depth": protocol.judge_final,
        "new_judged": len(missing),
        "reused_judged": len(final_ids) - len(missing),
        "search_unique_judged": result["unique_judged"],
    }
    result["unique_judged"] = len(judged)
    result["judge_tie_break_cutoff"] = protocol.judge_final
    result["ranking_policy"] = "judge_reranker_weighted_rrf_clip_id_v1"
    result["retrieval_ranks"] = {
        "text": {clip: i for i, clip in enumerate(text, 1)},
        "video": {clip: i for i, clip in enumerate(video, 1)},
    }
    result["final_scores"] = {
        clip: {
            "judge": judged[clip],
            "reranker": reranked[clip],
            "weighted_rrf": rrf[clip],
        }
        for clip in final_ids
    }
    return result
