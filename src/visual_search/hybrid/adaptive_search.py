# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Label-blind deterministic per-query weighted RRF search.

Injected pointwise stages own separate caches. This module cannot read labels,
media, files, or a retrieval service. A stage failure invalidates the query.
"""

import math
from dataclasses import dataclass
from numbers import Real


@dataclass(frozen=True)
class Protocol:
    """Immutable candidate depths, scoring budgets and weight-search limits."""

    depth: int = 200
    rrf_k: int = 60
    pool_size: int = 200
    judge_per_iteration: int = 100
    judge_final: int = 200
    max_trials: int = 9
    max_unique_reranked: int = 400
    max_unique_judged: int = 400
    min_improvement: float = 1e-6
    grid_denominator: int = 16
    failed_refinements: int = 2

    def __post_init__(self):
        """Reject inconsistent depths and budgets before any adapter is called."""
        for name in (
            "depth",
            "rrf_k",
            "pool_size",
            "judge_per_iteration",
            "judge_final",
            "max_trials",
            "max_unique_reranked",
            "max_unique_judged",
            "grid_denominator",
            "failed_refinements",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if (
            not self.judge_per_iteration
            <= self.judge_final
            <= self.pool_size
            <= self.depth
        ):
            raise ValueError(
                "Require iteration judge <= final judge <= rerank <= retrieval depth"
            )
        if self.max_unique_reranked < self.pool_size:
            raise ValueError("Rerank budget must cover the first trial")
        if self.max_unique_judged < self.judge_final:
            raise ValueError("Judge budget must cover final judging")
        if self.grid_denominator % 2:
            raise ValueError("Grid denominator must be even to include the 0.5 anchor")
        if (
            type(self.min_improvement) not in (int, float)
            or not math.isfinite(self.min_improvement)
            or self.min_improvement < 0
        ):
            raise ValueError("min_improvement must be finite and nonnegative")


def _score_value(value, *, independent=False):
    """Normalize real scalar scores to finite Python floats, excluding booleans.

    Independent scores must also lie in [0, 1]. Unsupported or unrepresentable
    values raise ValueError before entering a cache or final ranking.
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("Scoring response must contain finite real numbers")
    if independent and not 0 <= value <= 1:
        raise ValueError("Independent scores must be in [0, 1]")
    try:
        result = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("Scoring response must contain finite real numbers") from exc
    if not math.isfinite(result):
        raise ValueError("Scoring response must contain finite real numbers")
    return result


def unique(items):
    """Deduplicate identifiers while retaining their first retrieval position."""
    return list(dict.fromkeys(items))


def fuse(text, video, weight, protocol):
    """weight is the VIDEO fraction; absent branch contributes zero."""
    scores = weighted_rrf_scores(text, video, weight, protocol)
    return sorted(scores, key=lambda clip: (-scores[clip], clip))[: protocol.pool_size]


def weighted_rrf_scores(text, video, weight, protocol):
    """Return exact selected-weight fusion scores, before truncating the pool."""
    if not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("Invalid weight")
    scores = {}
    for ids, scale in ((text, 1 - weight), (video, weight)):
        if scale == 0:
            continue
        for rank, clip in enumerate(unique(ids)[: protocol.depth], 1):
            scores[clip] = scores.get(clip, 0.0) + scale / (protocol.rrf_k + rank)
    return scores


def search(text, video, rerank, judge, protocol=Protocol(), emit=lambda trial: None):
    """Evaluate anchors 0, .5, 1, then neighboring midpoints on the configured grid.

    Ties retain the lower video weight. Duplicate candidate sets are skipped,
    not failed refinements. Refinement probes nearest midpoints, lower first.
    """
    if min(len(unique(text)), len(unique(video))) < protocol.pool_size:
        raise ValueError("Insufficient retrieval depth")
    trials, skips, seen_sets, tested = [], [], set(), set()
    reranked, judged = {}, {}
    best = None
    failures = 0
    stop = "grid_exhausted"
    while len(trials) < protocol.max_trials:
        if len(tested) < 3:
            weight = (0.0, 0.5, 1.0)[len(tested)]
            refinement = False
        else:
            refinement = True
            b = best["video_weight"]
            neighbors = []
            for lo, hi in zip(sorted(tested), sorted(tested)[1:]):
                if b not in (lo, hi):
                    continue
                mid = (
                    round((lo + hi) / 2 * protocol.grid_denominator)
                    / protocol.grid_denominator
                )
                if lo < mid < hi:
                    neighbors.append(mid)
            if not neighbors:
                break
            weight = min(neighbors, key=lambda w: (abs(w - b), w))
        tested.add(weight)
        pool = fuse(text, video, weight, protocol)
        identity = tuple(sorted(pool))
        if identity in seen_sets:
            skips.append(
                {
                    "video_weight": weight,
                    "reason": "identical_candidate_set",
                    "equivalent_video_weight": next(
                        t["video_weight"]
                        for t in trials
                        if tuple(sorted(t["pool"])) == identity
                    ),
                }
            )
            continue
        seen_sets.add(identity)
        unseen = [clip for clip in pool if clip not in reranked]
        if len(reranked) + len(unseen) > protocol.max_unique_reranked:
            stop = "unique_rerank_budget"
            break
        for clip, value in rerank(unseen).items():
            if clip not in unseen:
                raise ValueError("Invalid rerank score")
            reranked[clip] = _score_value(value)
        if any(clip not in reranked for clip in pool):
            raise ValueError("Missing rerank score")
        ranking = sorted(pool, key=lambda clip: (-reranked[clip], clip))
        top = ranking[: protocol.judge_per_iteration]
        unseen_judge = [clip for clip in top if clip not in judged]
        after_trial = set(judged) | set(top)
        possible_finals = [set(ranking[: protocol.judge_final])]
        if best is not None:
            possible_finals.append(set(best["ranking"][: protocol.judge_final]))
        # Only one trial can win. Reserve enough for either outcome, not both.
        if (
            max(len(after_trial | final) for final in possible_finals)
            > protocol.max_unique_judged
        ):
            stop = "unique_judgment_budget"
            break
        for clip, value in judge(unseen_judge).items():
            if clip not in unseen_judge:
                raise ValueError("Invalid independent score")
            judged[clip] = _score_value(value, independent=True)
        if any(clip not in judged for clip in top):
            raise ValueError("Missing independent judgment")
        reward = sum(judged[clip] for clip in top) / protocol.judge_per_iteration
        trial = {
            "video_weight": weight,
            "pool": pool,
            "ranking": ranking,
            f"final_top{protocol.judge_per_iteration}": top,
            "reward": reward,
            "pool_size": len(pool),
            "new_reranked": len(unseen),
            "new_judged": len(unseen_judge),
            "cumulative_unique_reranked": len(reranked),
            "cumulative_unique_judged": len(judged),
        }
        improvement = best is None or reward > best["reward"] + protocol.min_improvement
        if improvement or (
            abs(reward - best["reward"]) <= protocol.min_improvement
            and weight < best["video_weight"]
        ):
            best = trial
        trials.append(trial)
        emit(trial)
        if refinement:
            failures = 0 if improvement else failures + 1
            if failures >= protocol.failed_refinements:
                stop = "two_failed_refinements"
                break
    else:
        stop = "trial_budget"
    return {
        "baseline": trials[0],
        "best": best,
        "trials": trials,
        "skipped": skips,
        "stop_reason": stop,
        "unique_reranked": len(reranked),
        "unique_judged": len(judged),
    }


def final_order(ranking, reranker_scores, judge_scores, rrf_scores, cutoff):
    """Judge first, then reranker, selected-weight RRF, and deterministic clip ID."""
    if type(cutoff) is not int or not 0 < cutoff <= len(ranking):
        raise ValueError("Invalid final judge cutoff")
    if len(set(ranking)) != len(ranking):
        raise ValueError("Duplicate clip in ranking")
    prefix = ranking[:cutoff]
    keys = {
        clip: (
            -_score_value(judge_scores.get(clip), independent=True),
            -_score_value(reranker_scores.get(clip)),
            -_score_value(rrf_scores.get(clip)),
            clip,
        )
        for clip in prefix
    }
    return sorted(prefix, key=keys.__getitem__) + list(ranking[cutoff:])
