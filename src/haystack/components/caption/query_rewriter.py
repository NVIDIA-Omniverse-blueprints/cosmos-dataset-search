# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LLM-based query rewriter for caption keyword search.

Expands a short user query into multiple semantically related search variants
to improve recall. For example, "nudge" becomes ["lateral shift", "steering
correction", "veering slightly", "small swerve", "gentle drift"]. Results
from all variants are unioned by the CaptionFTSSearchComponent.

Ported from SIL WHEEL's query_rewriter.py (MR !22).
"""

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

import requests
from haystack import component

logger = logging.getLogger(__name__)

_STOP_WORDS = frozenset(
    {"a", "an", "the", "of", "to", "in", "on", "at", "for", "with", "by", "is", "are"}
)

_SYSTEM_PROMPT = """\
You generate short search rewrites for an autonomous-vehicle video caption retrieval system.

Retrieval context:
- Captions are descriptive text about road entities, traffic infrastructure, and ego behavior.
- Search uses strict keyword matching, so short phrases improve recall.
- The system unions results across all rewrites.

Task:
- Convert a user query into short, semantically equivalent alternatives that are likely to appear in VLM captions.
- Prefer concrete scene/action wording over abstract terms.

Rules:
1. Every rewrite must be 1 to 3 words.
2. Preserve the original intent; do not broaden into unrelated scenarios.
3. Use natural caption-like wording (e.g., "lane change", "pedestrian crossing", "steering correction").
4. Each rewrite must be a self-contained phrase. Never end with articles, prepositions, or stop words (a, an, the, of, to, in, on, at, for, with, by).
5. Keep rewrites concise. No explanations, no analysis, no markdown.
6. Return valid JSON only following the requested schema."""

_USER_PROMPT = """\
User query: {query}

Generate exactly {num_rewrites} rewrites.

Examples (style guide only):
- Input: "nudge"
  Output candidates: ["lateral shift", "steering correction", "veering slightly", "small swerve", "gentle drift"]
- Input: "pedestrian crossing the street"
  Output candidates: ["pedestrian crossing", "person crossing", "crossing pedestrian", "street crossing", "walking across"]
- Input: "lane change"
  Output candidates: ["lane change", "changing lanes", "lane switch", "lane merge", "lateral move"]

Output format (JSON only):
{{
  "rewrites": [
    "1-3 word rewrite",
    "1-3 word rewrite"
  ]
}}"""


def _normalize_rewrite(text: str) -> str:
    """Lowercase, collapse whitespace, truncate to 3 words, strip trailing stop words."""
    cleaned = re.sub(r"\s+", " ", str(text or "").strip().lower())
    words = [w for w in cleaned.split(" ") if w]
    if not words:
        return ""
    words = words[:3]
    while len(words) > 1 and words[-1] in _STOP_WORDS:
        words.pop()
    return " ".join(words)


def _parse_json_response(text: str) -> dict:
    """Parse JSON from LLM output, stripping markdown fences if present."""
    text = text.strip()
    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        return {}


def _extract_rewrites(response: Any) -> List[str]:
    """Pull rewrite strings from the parsed LLM response, normalize, and deduplicate."""
    if isinstance(response, list):
        raw = response
    elif isinstance(response, dict):
        raw = response.get("rewrites") or response.get("queries") or []
    else:
        return []

    seen: set = set()
    out: List[str] = []
    for item in raw:
        text = _normalize_rewrite(item if isinstance(item, str) else str(item))
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


@component
class QueryRewriterComponent:
    """Expands a caption search query into semantically related variants via an LLM.

    Uses an OpenAI-compatible chat completions endpoint. Self-disables
    (passthrough) if llm_url is empty or no API key is configured.

    Parameters
    ----------
    llm_url:
        Base URL of the LLM service (e.g.
        "http://cosmos-reason.default.svc.cluster.local:8000").
    model_name:
        Model identifier for the LLM.
    api_key:
        API key. Falls back to QUERY_REWRITE_LLM_KEY env var.
    num_rewrites:
        Number of rewrite variants to request from the LLM.
    timeout:
        HTTP request timeout in seconds.
    """

    def __init__(
        self,
        llm_url: str = "",
        model_name: str = "",
        api_key: Optional[str] = None,
        num_rewrites: int = 5,
        timeout: int = 30,
    ):
        self.llm_url = (llm_url or os.environ.get("QUERY_REWRITE_LLM_URL", "")).rstrip(
            "/"
        )
        self.model_name = model_name or os.environ.get("QUERY_REWRITE_LLM_MODEL", "")
        self.api_key = api_key or os.environ.get("QUERY_REWRITE_LLM_KEY", "")
        self.num_rewrites = num_rewrites
        self.timeout = timeout

    @property
    def enabled(self) -> bool:
        return bool(self.llm_url and self.api_key and self.model_name)

    def _call_llm(self, query: str, num_rewrites: int) -> List[str]:
        prompt = _USER_PROMPT.format(query=query, num_rewrites=num_rewrites)
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.7,
            "max_tokens": 512,
            "response_format": {"type": "json_object"},
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        resp = requests.post(
            f"{self.llm_url}/v1/chat/completions",
            json=payload,
            headers=headers,
            timeout=(10, self.timeout),
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        parsed = _parse_json_response(content)
        return _extract_rewrites(parsed)

    def rewrite(self, query: str, num_rewrites: Optional[int] = None) -> List[str]:
        """Rewrite a query, returning the list of expanded variants (excludes original).

        Pass `num_rewrites` per-call to avoid mutating the shared singleton's
        state under concurrent requests.
        """
        if not self.enabled or not query:
            return []
        n = num_rewrites if num_rewrites is not None else self.num_rewrites
        try:
            rewrites = self._call_llm(query, n)
            return [r for r in rewrites if r.lower() != query.strip().lower()]
        except Exception as e:
            logger.warning("Query rewrite failed: %s", e)
            return []

    @component.output_types(
        caption_query=str,
        caption_extra_queries=Optional[List[str]],
    )
    def run(
        self,
        caption_query: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        if not caption_query or not self.enabled:
            return {
                "caption_query": caption_query or "",
                "caption_extra_queries": None,
            }
        extra = self.rewrite(caption_query)
        return {
            "caption_query": caption_query,
            "caption_extra_queries": extra if extra else None,
        }
