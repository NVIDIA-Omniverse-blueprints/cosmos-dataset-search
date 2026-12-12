# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent adaptive-judge configuration for OpenAI-compatible endpoints.

These settings configure only the added evidence-scoring judge. The production
visual reranker continues to use its existing REFINEMENT_* settings and is
passed directly to rank_branches. The judge scorer owns its prompt, shared raw
observations and response parsing.
"""

import math
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from numbers import Real
from typing import Callable, Iterator, Mapping, Sequence

from ..refinement.openai_client import OpenAICompatibleClient
from .adaptive_retrieval import ScoreStage

JudgeScorer = Callable[[OpenAICompatibleClient, str, Sequence[str]], Mapping[str, Real]]


@dataclass(frozen=True)
class AdaptiveJudgeConfig:
    """Explicit deployment settings; no implicit model or provider default."""

    model: str
    base_url: str
    api_key: str = field(repr=False)
    timeout_seconds: float = 3720.0
    max_retries: int = 2

    def __post_init__(self) -> None:
        if type(self.max_retries) is not int or not 0 <= self.max_retries <= 10:
            raise ValueError("ADAPTIVE_JUDGE_MAX_RETRIES must be between 0 and 10")
        for name in ("model", "base_url", "api_key"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"ADAPTIVE_JUDGE_{name.upper()} is required.")
            object.__setattr__(self, name, value.strip())
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError(
                "ADAPTIVE_JUDGE_TIMEOUT_SECONDS must be finite and greater than zero."
            )

    @classmethod
    def from_env(
        cls, environ: Mapping[str, str] | None = None
    ) -> "AdaptiveJudgeConfig":
        """Read only adaptive-judge settings when explicitly requested."""
        env = os.environ if environ is None else environ
        raw_timeout = env.get("ADAPTIVE_JUDGE_TIMEOUT_SECONDS", "3720")
        try:
            timeout = float(raw_timeout)
        except (TypeError, ValueError):
            raise ValueError(
                "ADAPTIVE_JUDGE_TIMEOUT_SECONDS must be a number."
            ) from None
        return cls(
            model=env.get("ADAPTIVE_JUDGE_MODEL", ""),
            base_url=env.get("ADAPTIVE_JUDGE_BASE_URL", ""),
            api_key=env.get("ADAPTIVE_JUDGE_API_KEY", ""),
            timeout_seconds=timeout,
            max_retries=int(env.get("ADAPTIVE_JUDGE_MAX_RETRIES", "2")),
        )


@contextmanager
def configured_judge(
    score: JudgeScorer,
    *,
    config: AdaptiveJudgeConfig | None = None,
) -> Iterator[ScoreStage]:
    """Bind an independent scorer to its configured client for ``rank_branches``.

    ``score(client, raw_query, candidate_ids)`` must use the supplied client and
    return one score in [0, 1] per requested ID. The scorer owns model-specific
    prompts, raw evidence and structured-output settings, and must not consume
    reranker scores or verdicts. ``rank_branches`` validates and caches scores.

    The context owns the HTTP session. Retry behavior follows the explicit
    adaptive judge configuration; no model fallback is performed.
    """
    if config is None:
        config = AdaptiveJudgeConfig.from_env()
    with OpenAICompatibleClient(
        model=config.model,
        base_url=config.base_url,
        api_key=config.api_key,
        timeout_seconds=config.timeout_seconds,
        max_retries=config.max_retries,
    ) as client:

        def judge(raw_query: str, candidate_ids: Sequence[str]) -> Mapping[str, Real]:
            """Call the added judge with its selected model and raw inputs."""
            return score(client, raw_query, candidate_ids)

        yield judge
